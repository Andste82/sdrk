//! Store-to-load dependencies through memory in a simulated loop.
//!
//! `llvm-mca` knows no addresses: with its default `-noalias=true` a load never waits for a
//! store, so a value that a loop carries through memory (a state kept in a stack slot or in the
//! linear memory of a wasm module, a spilled loop-carried register) loses its chain, and with
//! `-noalias=false` every load waits for every older store, which serializes the input loads of
//! every streaming loop behind its output stores. This module finds the loads that read what a
//! store of the same loop wrote, from the text of the loop: a store and a later load of the same
//! address expression whose address registers no instruction in between writes, within one
//! iteration and across the back edge (the text is simulated as a loop that repeats back to
//! back). Code outside every loop of the graph of its object that runs once per call of the
//! measured entry ([`Shape::Straight`]) is repeated back to back only to time it: one call of
//! it has no back edge, so its pairs stay within one repetition. Calls are not edges of that
//! graph, so a function called from a loop of its caller lies outside every loop too; it runs
//! many times per call of the entry, and the state it keeps in its object from one call to the
//! next (a load at its top of what its call before stored at its end) is a chain: such code is
//! a [`Shape::Loop`] (`crate::mca::straight_shape`, by the counts of the profile).
//! `assets/llvm-mca-23.1.1-sdrk-memdep.patch` adds the option `-store-to-load` to
//! `llvm-mca`, which orders exactly these loads after their stores, as `-noalias=false` orders a
//! load after a store, and leaves every other load free.
//!
//! What it does not see (the remaining blind spot of `docs/performance.md`): the same address
//! written as two different expressions (another base register with the same value, another
//! displacement that overlaps), and addresses relative to the instruction pointer.

use std::collections::BTreeSet;

/// How an instruction touches its memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    /// It reads it.
    Load,
    /// It writes it.
    Store,
    /// It reads and writes it (an x86 instruction with a memory destination).
    LoadStore,
}

impl Access {
    fn loads(self) -> bool {
        matches!(self, Access::Load | Access::LoadStore)
    }

    fn stores(self) -> bool {
        matches!(self, Access::Store | Access::LoadStore)
    }
}

/// The memory operand of one instruction: how it is accessed, the address expression as written
/// (without spaces) and its address registers (64-bit names).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Memory {
    access: Access,
    address: String,
    registers: BTreeSet<String>,
}

/// What one instruction does that matters here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Effect {
    /// The memory operand, if it is one the analysis can follow.
    memory: Option<Memory>,
    /// The general registers it writes (64-bit names).
    writes: BTreeSet<String>,
    /// It may write any register or memory (a call): no dependency is followed across it.
    barrier: bool,
}

/// What a simulated unit is in the program, which decides whether its loads read the stores of
/// the repetition before. `llvm-mca` repeats every unit back to back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// A loop body, or a block that stands for one (the per-block mode, a body simulated block
    /// by block, code outside every loop of its object that a caller's loop enters per sample
    /// or per item): the repetitions are the iterations, and a load reads the stores of the
    /// iteration before across the back edge.
    Loop,
    /// Code outside every loop of the graph of its object (the whole-loop mode) that runs once
    /// per call of the measured entry, on new data, separated from the call before by the
    /// caller's code; the repetitions only time it. A load reads only the stores before it in
    /// the same repetition.
    Straight,
}

/// The store-to-load dependencies of `text`, simulated as a unit of `shape`: `(store, load)`
/// pairs of positions in `text`, each load with the latest store before it (in the same
/// iteration, or for a [`Shape::Loop`] in the iteration before) that writes the same address
/// expression while no instruction in between writes one of its address registers. A load has
/// at most one store; in a loop an instruction that reads and writes its memory operand can be
/// both, and its own store of the iteration before (the pair `(i, i)`). `aarch64` selects the
/// syntax of `objdump` for AArch64, else x86-64 AT&T.
#[must_use]
pub fn store_to_load(text: &[String], aarch64: bool, shape: Shape) -> Vec<(usize, usize)> {
    let effects: Vec<Effect> = text
        .iter()
        .map(|t| {
            if aarch64 {
                aarch64_effect(t)
            } else {
                x86_effect(t)
            }
        })
        .collect();
    let n = effects.len();
    let mut pairs = Vec::new();
    for (l, load) in effects.iter().enumerate() {
        let Some(m) = load.memory.as_ref().filter(|m| m.access.loads()) else {
            continue;
        };
        // Backwards from the load: the instructions before it in this iteration, then in a
        // loop those after it in the iteration before, then the load itself in the iteration
        // before.
        let reach = match shape {
            Shape::Loop => n,
            Shape::Straight => l,
        };
        for step in 1..=reach {
            let p = (l + n - step) % n;
            let Some(e) = effects.get(p) else { break };
            if let Some(s) = e.memory.as_ref()
                && s.access.stores()
                && s.address == m.address
            {
                pairs.push((p, l));
                break;
            }
            if e.barrier || e.writes.iter().any(|r| m.registers.contains(r)) {
                break;
            }
        }
    }
    pairs.sort_unstable();
    pairs
}

/// The argument of the patched `llvm-mca` for the pairs of [`store_to_load`]
/// (`-store-to-load=<store>:<load>,...`), `None` without pairs. The patch takes line numbers
/// of its input (from 1), not instruction positions, because a line can hold more than one
/// instruction (`data16 cs nopw 0x0(%rax,%rax,1)` is three); `first_line` is the line of
/// `text[0]` in the input.
#[must_use]
pub fn store_to_load_arg(pairs: &[(usize, usize)], first_line: usize) -> Option<String> {
    (!pairs.is_empty()).then(|| {
        format!(
            "-store-to-load={}",
            pairs
                .iter()
                .map(|(s, l)| format!("{}:{}", s + first_line, l + first_line))
                .collect::<Vec<_>>()
                .join(",")
        )
    })
}

/// Splits operands at the commas outside parentheses, brackets and braces.
fn split_operands(operands: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for c in operands.chars() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            out.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(c);
        }
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_string());
    }
    out
}

/// The 64-bit name of an x86-64 general register of any width (`al`, `ax`, `eax`, `rax`,
/// `r8b`, `r8w`, `r8d`, `r8`, `sil`, ...), without its `%`; `None` for other registers.
fn x86_gpr(r: &str) -> Option<String> {
    const LEGACY: [(&str, [&str; 5]); 8] = [
        ("rax", ["al", "ah", "ax", "eax", "rax"]),
        ("rbx", ["bl", "bh", "bx", "ebx", "rbx"]),
        ("rcx", ["cl", "ch", "cx", "ecx", "rcx"]),
        ("rdx", ["dl", "dh", "dx", "edx", "rdx"]),
        ("rsi", ["sil", "si", "esi", "rsi", "rsi"]),
        ("rdi", ["dil", "di", "edi", "rdi", "rdi"]),
        ("rbp", ["bpl", "bp", "ebp", "rbp", "rbp"]),
        ("rsp", ["spl", "sp", "esp", "rsp", "rsp"]),
    ];
    if let Some((name, _)) = LEGACY.iter().find(|(_, forms)| forms.contains(&r)) {
        return Some((*name).to_string());
    }
    let n = r.strip_prefix('r')?;
    let digits = n.trim_end_matches(['b', 'w', 'd']);
    let v: u32 = digits.parse().ok()?;
    (8..=15).contains(&v).then(|| format!("r{v}"))
}

/// The general registers named in an operand (64-bit names).
fn x86_gprs_in(operand: &str) -> BTreeSet<String> {
    operand
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '%'))
        .filter_map(|w| w.strip_prefix('%'))
        .filter_map(x86_gpr)
        .collect()
}

/// The memory operand of x86-64 AT&T syntax: an operand with an address in parentheses
/// (`0x8(%rax,%rdx,1)`, `%fs:0x28`, ...) or an absolute address; a mask or broadcast in braces
/// after it is not part of the address. `None` for a register, an immediate, a jump target or
/// an address relative to `%rip`.
fn x86_address(operand: &str) -> Option<(String, BTreeSet<String>)> {
    let operand = operand.split('{').next().unwrap_or_default().trim();
    let operand = operand.strip_prefix('*').unwrap_or(operand);
    if operand.is_empty() || operand.starts_with('$') {
        return None;
    }
    let is_memory = operand.contains('(')
        || operand.contains(':')
        || operand.starts_with("0x")
        || operand.chars().all(|c| c.is_ascii_digit());
    if !is_memory || (operand.starts_with('%') && !operand.contains(':')) {
        return None;
    }
    if operand.contains("%rip") || operand.contains("%eip") {
        return None;
    }
    let inside = operand
        .split_once('(')
        .map_or("", |(_, rest)| rest.trim_end_matches(')'));
    // A vector index (a gather or scatter) reaches many addresses.
    if inside.contains("mm") {
        return None;
    }
    Some((
        operand.chars().filter(|c| !c.is_whitespace()).collect(),
        x86_gprs_in(inside),
    ))
}

/// The mnemonics whose memory operand, as the last operand, is written only: the moves
/// (also of mask registers, `kmovw %k1,0x10(%rsp)`), extractions and stores, and the x87
/// stores, which have that operand alone (`fstps 0x8(%rsp)`, `fistpl`, `fnstcw`).
const X86_STORES: [&str; 23] = [
    "mov",
    "vmov",
    "vextract",
    "extract",
    "pextr",
    "vpextr",
    "vcvtps2ph",
    "vpmov",
    "vmaskmov",
    "vpmaskmov",
    "maskmov",
    "vcompress",
    "vpcompress",
    "set",
    "stmxcsr",
    "vstmxcsr",
    "kmov",
    "fst",
    "fist",
    "fnst",
    "fbstp",
    "fnsave",
    "fsave",
];

/// The stores whose memory destination `llvm-mca` 23.1.1 does not mark as written (the AVX-512
/// extractions of 256 bits of 32-bit lanes and of 128 bits of 64-bit lanes without a mask,
/// `vextracti32x8 $0x1,%zmm0,0x20(%rsp)`; with a mask they are stores): it simulates them
/// without a store, so no load can be ordered after them, and a pair naming one would be
/// refused. Their memory operand is not followed (a blind spot of `docs/performance.md`).
const X86_STORES_UNSEEN_BY_MCA: [&str; 4] = [
    "vextracti32x8",
    "vextractf32x8",
    "vextracti64x2",
    "vextractf64x2",
];

/// The instructions with a single operand that read and write it (`incl (%rdi)`,
/// `shll (%rdi)`, a shift or rotation by one).
const X86_READ_MODIFY_WRITE_1: [&str; 12] = [
    "inc", "dec", "neg", "not", "shl", "shr", "sal", "sar", "rol", "ror", "rcl", "rcr",
];

/// Whether an x86-64 instruction is a string instruction, which moves its address registers:
/// `stos`, `lods`, `scas` and `cmps` with its size suffix (`cmpsb`, `cmpsl`; not the SSE
/// compares `cmpss` and `cmpsd`, AT&T syntax writes the string compare of 32 bits `cmpsl`).
fn x86_string(mnemonic: &str) -> bool {
    ["stos", "lods", "scas"]
        .iter()
        .any(|m| mnemonic.starts_with(m))
        || matches!(mnemonic, "cmpsb" | "cmpsw" | "cmpsl" | "cmpsq")
}

/// The mnemonic of an x86-64 instruction and the text of its operands, without the prefixes
/// written as words of their own (`lock`, `rep`, `notrack`, `data16`, ...).
fn x86_mnemonic(text: &str) -> (&str, &str) {
    let mut words = text.trim().splitn(2, char::is_whitespace);
    let mut mnemonic = words.next().unwrap_or_default();
    let mut rest = words.next().unwrap_or_default().trim();
    while matches!(
        mnemonic,
        "lock"
            | "rep"
            | "repz"
            | "repe"
            | "repnz"
            | "repne"
            | "notrack"
            | "data16"
            | "addr32"
            | "bnd"
            | "cs"
            | "ds"
    ) {
        let mut w = rest.splitn(2, char::is_whitespace);
        mnemonic = w.next().unwrap_or_default();
        rest = w.next().unwrap_or_default().trim();
    }
    (mnemonic, rest)
}

/// The general registers an x86-64 instruction writes without naming them.
fn x86_implicit_writes(mnemonic: &str, operands: usize) -> &'static [&'static str] {
    let stripped = mnemonic
        .strip_suffix(['b', 'w', 'l', 'q'])
        .unwrap_or(mnemonic);
    let named = [mnemonic, stripped].iter().any(|x| {
        matches!(
            *x,
            "mul"
                | "div"
                | "idiv"
                | "cmpxchg"
                | "cmpxchg8b"
                | "cmpxchg16b"
                | "cpuid"
                | "rdtsc"
                | "rdtscp"
                | "cqto"
                | "cltq"
                | "cltd"
                | "cwtl"
                | "cwtd"
                | "cbtw"
                | "cdqe"
                | "cdq"
                | "cqo"
        )
    });
    if ["push", "pop", "ret", "leave", "enter"]
        .iter()
        .any(|m| mnemonic.starts_with(m))
    {
        &["rsp", "rbp"]
    } else if x86_string(mnemonic) || ["lahf", "xlat"].iter().any(|m| mnemonic.starts_with(m)) {
        &["rax", "rcx", "rsi", "rdi"]
    } else if named || (mnemonic.starts_with("imul") && operands == 1) {
        &["rax", "rbx", "rcx", "rdx"]
    } else if mnemonic.starts_with("loop") {
        &["rcx"]
    } else {
        &[]
    }
}

/// Whether an x86-64 instruction only reads its operands (a compare, a test, a push).
fn x86_reads_only(mnemonic: &str) -> bool {
    [
        "cmp", "test", "bt", "ucomis", "comis", "vucomis", "vcomis", "ptest", "vptest", "push",
    ]
    .iter()
    .any(|m| mnemonic.starts_with(m))
        && !["bts", "btr", "btc", "cmpxchg"]
            .iter()
            .any(|m| mnemonic.starts_with(m))
}

/// How an x86-64 instruction with one memory operand, at `index` of `operands`, accesses it:
/// a source is read; a destination (the last operand) is written by the moves, extractions and
/// stores of [`X86_STORES`], read by the compares and single-operand reads, and read and
/// written by the rest (`add %eax,0x8(%rdi)`, `incl (%rdi)`, `shll (%rdi)`).
fn x86_access(mnemonic: &str, index: usize, operands: usize) -> Access {
    if index + 1 != operands {
        Access::Load
    } else if X86_STORES.iter().any(|m| mnemonic.starts_with(m)) {
        Access::Store
    } else if x86_reads_only(mnemonic)
        || operands == 1
            && !X86_READ_MODIFY_WRITE_1
                .iter()
                .any(|m| mnemonic.starts_with(m))
    {
        Access::Load
    } else {
        Access::LoadStore
    }
}

/// What an x86-64 instruction of `objdump` (AT&T syntax) does to memory and to the general
/// registers.
fn x86_effect(text: &str) -> Effect {
    let (mnemonic, rest) = x86_mnemonic(text);
    let operands = split_operands(rest);
    let mut effect = Effect::default();
    if mnemonic.starts_with("call") || mnemonic.starts_with("syscall") {
        effect.barrier = true;
        return effect;
    }
    effect.writes.extend(
        x86_implicit_writes(mnemonic, operands.len())
            .iter()
            .map(ToString::to_string),
    );
    // The destination register of AT&T syntax is the last operand; `xchg` and `xadd` write
    // both.
    if !x86_reads_only(mnemonic)
        && let Some(dst) = operands.last()
        && x86_address(dst).is_none()
    {
        effect.writes.extend(x86_gprs_in(dst));
    }
    if mnemonic.starts_with("xchg") || mnemonic.starts_with("xadd") {
        for o in operands.iter().filter(|o| x86_address(o).is_none()) {
            effect.writes.extend(x86_gprs_in(o));
        }
    }
    // `mulx` writes its last two operands.
    if mnemonic.starts_with("mulx") {
        for o in operands.iter().skip(1).filter(|o| x86_address(o).is_none()) {
            effect.writes.extend(x86_gprs_in(o));
        }
    }
    if ["lea", "nop", "prefetch", "clflush", "clwb", "j"]
        .iter()
        .any(|m| mnemonic.starts_with(m))
        || X86_STORES_UNSEEN_BY_MCA.contains(&mnemonic)
            && !operands.last().is_some_and(|o| o.contains("{%k"))
    {
        return effect;
    }
    let memories: Vec<(usize, (String, BTreeSet<String>))> = operands
        .iter()
        .enumerate()
        .filter_map(|(i, o)| x86_address(o).map(|a| (i, a)))
        .collect();
    if memories.len() > 1 || x86_string(mnemonic) {
        // A string instruction: it moves its address registers.
        effect
            .writes
            .extend(["rax", "rcx", "rsi", "rdi"].map(ToString::to_string));
        return effect;
    }
    if let Some((index, (address, registers))) = memories.into_iter().next() {
        effect.memory = Some(Memory {
            access: x86_access(mnemonic, index, operands.len()),
            address,
            registers,
        });
    }
    effect
}

/// The 64-bit name of an AArch64 general register (`x0`/`w0` -> `x0`, `sp`/`wsp` -> `sp`);
/// `None` for others (`xzr`, vector registers).
fn aarch64_gpr(r: &str) -> Option<String> {
    let r = r.trim();
    if r == "sp" || r == "wsp" {
        return Some("sp".to_string());
    }
    let n = r.strip_prefix('x').or_else(|| r.strip_prefix('w'))?;
    let v: u32 = n.parse().ok()?;
    (v <= 30).then(|| format!("x{v}"))
}

/// What an AArch64 instruction of `objdump` does to memory and to the general registers.
fn aarch64_effect(text: &str) -> Effect {
    let mut words = text.trim().splitn(2, char::is_whitespace);
    let mnemonic = words.next().unwrap_or_default();
    let rest = words.next().unwrap_or_default().trim();
    let operands = split_operands(rest);
    let mut effect = Effect::default();
    if matches!(
        mnemonic,
        "bl" | "blr" | "blraa" | "blrab" | "blraaz" | "blrabz" | "svc"
    ) {
        effect.barrier = true;
        return effect;
    }
    let address = operands
        .iter()
        .enumerate()
        .find(|(_, o)| o.starts_with('['));
    // The writeback forms (`[x0, #16]!`, `[x0], #16`) change the address register.
    let writeback = address.is_some_and(|(i, o)| o.ends_with('!') || i + 1 < operands.len());
    let is_load = mnemonic.starts_with("ld");
    let is_store = mnemonic.starts_with("st");
    let status = matches!(
        mnemonic,
        "stxr" | "stlxr" | "stxp" | "stlxp" | "stxrb" | "stxrh" | "stlxrb" | "stlxrh"
    );
    let reads_only = matches!(
        mnemonic,
        "cmp"
            | "cmn"
            | "tst"
            | "fcmp"
            | "fcmpe"
            | "ccmp"
            | "ccmn"
            | "fccmp"
            | "fccmpe"
            | "prfm"
            | "prfum"
            | "cbz"
            | "cbnz"
            | "tbz"
            | "tbnz"
            | "b"
            | "br"
            | "ret"
            | "nop"
    ) || mnemonic.starts_with("b.");
    let written = if reads_only || (is_store && !status) {
        0
    } else if matches!(mnemonic, "ldp" | "ldnp" | "ldpsw" | "ldxp" | "ldaxp") {
        2
    } else {
        1
    };
    for o in operands.iter().take(written) {
        effect.writes.extend(aarch64_gpr(o));
    }
    let Some((_, operand)) = address else {
        return effect;
    };
    let inside = operand
        .trim_end_matches('!')
        .trim_start_matches('[')
        .trim_end_matches(']');
    let registers: BTreeSet<String> = split_operands(inside)
        .iter()
        .filter_map(|o| aarch64_gpr(o.split_whitespace().next().unwrap_or_default()))
        .collect();
    if writeback {
        effect.writes.extend(registers);
        return effect;
    }
    // Atomics (`ldadd`, `swp`, `cas`) and the exclusive pairs are left out.
    let access = if is_load && !mnemonic.starts_with("ldadd") && !mnemonic.starts_with("ldset") {
        Access::Load
    } else if is_store && !status {
        Access::Store
    } else {
        return effect;
    };
    effect.memory = Some(Memory {
        access,
        address: inside.chars().filter(|c| !c.is_whitespace()).collect(),
        registers,
    });
    effect
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No pair.
    const NONE: [(usize, usize); 0] = [];

    fn lines(t: &[&str]) -> Vec<String> {
        t.iter().map(ToString::to_string).collect()
    }

    /// The loop of GNU Radio's `agc_cc` in its wasm32 build, compiled by Cranelift: the gain
    /// lives in linear memory, loaded at the top of every sample (`0x8(%rax,%rdx,1)`) and
    /// stored at the end. The outputs go through `%rsi`, which the loop sets anew before every
    /// access, so their stores feed no load.
    #[test]
    fn the_gain_of_the_wasm_agc_goes_through_memory() {
        let text = lines(&[
            "vmovss 0xc(%rax,%rdx,1),%xmm0",
            "vmovss (%rax,%rdx,1),%xmm2",
            "vmovss 0x4(%rax,%rdx,1),%xmm4",
            "mov %r8d,%esi",
            "vmovss (%rax,%rsi,1),%xmm1",
            "vmovss 0x8(%rax,%rdx,1),%xmm5",
            "lea 0x4(%r8),%esi",
            "vmovss (%rax,%rsi,1),%xmm3",
            "vmulss %xmm5,%xmm1,%xmm1",
            "vmulss %xmm1,%xmm1,%xmm6",
            "vmulss %xmm5,%xmm3,%xmm3",
            "vmulss %xmm3,%xmm3,%xmm7",
            "vaddss %xmm7,%xmm6,%xmm6",
            "vxorps %xmm7,%xmm7,%xmm7",
            "vsqrtss %xmm6,%xmm7,%xmm6",
            "vsubss %xmm6,%xmm4,%xmm4",
            "vmulss %xmm4,%xmm2,%xmm2",
            "vaddss %xmm5,%xmm2,%xmm2",
            "vucomiss %xmm0,%xmm2",
            "movdqa %xmm2,%xmm4",
            "movaps %xmm0,%xmm4",
            "vucomiss 0x44(%rip),%xmm0",
            "movaps %xmm4,%xmm2",
            "vmovss %xmm2,0x8(%rax,%rdx,1)",
            "lea 0x4(%rcx),%esi",
            "vmovss %xmm3,(%rax,%rsi,1)",
            "mov %ecx,%esi",
            "vmovss %xmm1,(%rax,%rsi,1)",
            "sub $0x1,%r9d",
            "add $0x8,%r8d",
            "add $0x8,%ecx",
            "test %r9d,%r9d",
        ]);
        assert_eq!(store_to_load(&text, false, Shape::Loop), [(23, 5)]);
        assert_eq!(
            store_to_load_arg(&store_to_load(&text, false, Shape::Loop), 1).as_deref(),
            Some("-store-to-load=24:6")
        );
    }

    #[test]
    fn a_streaming_loop_has_no_dependency() {
        // In place: the pointer moves between the store and the next load.
        let in_place = lines(&[
            "vmovups (%rdi),%ymm0",
            "vmulps %ymm1,%ymm0,%ymm0",
            "vmovups %ymm0,(%rdi)",
            "add $0x20,%rdi",
        ]);
        assert_eq!(store_to_load(&in_place, false, Shape::Loop), NONE);
        // Input and output through other bases.
        let apart = lines(&[
            "vmovups (%rsi,%rax,1),%ymm0",
            "vmulps %ymm1,%ymm0,%ymm0",
            "vmovups %ymm0,(%rdx,%rax,1)",
            "add $0x20,%rax",
        ]);
        assert_eq!(store_to_load(&apart, false, Shape::Loop), NONE);
        assert_eq!(store_to_load_arg(&[], 1), None);
        let a64 = lines(&[
            "ldr q0, [x0, x8]",
            "fmul v0.4s, v0.4s, v1.4s",
            "str q0, [x0, x8]",
            "add x8, x8, #0x10",
        ]);
        assert_eq!(store_to_load(&a64, true, Shape::Loop), NONE);
        let post_index = lines(&["ldr s0, [x0]", "fmul s0, s0, s1", "str s0, [x0], #4"]);
        assert_eq!(store_to_load(&post_index, true, Shape::Loop), NONE);
    }

    #[test]
    fn a_state_in_memory_is_followed() {
        // Within one iteration and across the back edge, on both instruction sets.
        let x86 = lines(&[
            "movss 0x10(%rsp),%xmm0",
            "mulss %xmm1,%xmm0",
            "movss %xmm0,0x10(%rsp)",
            "movss 0x10(%rsp),%xmm2",
            "cmp %rsp,%rax",
        ]);
        assert_eq!(store_to_load(&x86, false, Shape::Loop), [(2, 0), (2, 3)]);
        let a64 = lines(&[
            "ldr s0, [x0, #8]",
            "fmul s0, s0, s1",
            "str s0, [x0, #8]",
            "subs x9, x9, #0x1",
        ]);
        assert_eq!(store_to_load(&a64, true, Shape::Loop), [(2, 0)]);
        // A read-modify-write depends on itself in the iteration before.
        let rmw = lines(&["addl $0x1,0x8(%rdi)", "add $0x4,%rsi"]);
        assert_eq!(store_to_load(&rmw, false, Shape::Loop), [(0, 0)]);
        // The latest store counts.
        let two = lines(&["mov %eax,(%rdi)", "mov %ecx,(%rdi)", "mov (%rdi),%edx"]);
        assert_eq!(store_to_load(&two, false, Shape::Loop), [(1, 2)]);
    }

    /// Code outside every loop runs once per call: a load at its top does not read the store at
    /// its end (that would be the call before, on other data), a load after a store of the same
    /// call does. The same text as a loop keeps the pair across the back edge.
    #[test]
    fn a_straight_block_has_no_pair_across_its_repetitions() {
        let x86 = lines(&[
            "movss 0x10(%rsp),%xmm0",
            "mulss %xmm1,%xmm0",
            "movss %xmm0,0x10(%rsp)",
            "movss 0x10(%rsp),%xmm2",
            "cmp %rsp,%rax",
        ]);
        assert_eq!(store_to_load(&x86, false, Shape::Straight), [(2, 3)]);
        assert_eq!(store_to_load(&x86, false, Shape::Loop), [(2, 0), (2, 3)]);
        let a64 = lines(&[
            "ldr s0, [x0, #8]",
            "fmul s0, s0, s1",
            "str s0, [x0, #8]",
            "subs x9, x9, #0x1",
        ]);
        assert_eq!(store_to_load(&a64, true, Shape::Straight), NONE);
        assert_eq!(store_to_load(&a64, true, Shape::Loop), [(2, 0)]);
        // A read-modify-write does not read its own store of a call before.
        let rmw = lines(&["addl $0x1,0x8(%rdi)", "add $0x4,%rsi"]);
        assert_eq!(store_to_load(&rmw, false, Shape::Straight), NONE);
        // The latest store before the load counts, as in a loop.
        let two = lines(&[
            "mov (%rdi),%edx",
            "mov %eax,(%rdi)",
            "mov %ecx,(%rdi)",
            "mov (%rdi),%edx",
        ]);
        assert_eq!(store_to_load(&two, false, Shape::Straight), [(2, 3)]);
        assert_eq!(store_to_load(&two, false, Shape::Loop), [(2, 0), (2, 3)]);
    }

    #[test]
    fn a_written_address_register_or_a_call_ends_the_search() {
        let x86 = lines(&["mov (%rdi),%eax", "mov %eax,(%rdi)", "mov 0x8(%rsi),%rdi"]);
        assert_eq!(store_to_load(&x86, false, Shape::Loop), NONE);
        let partial = lines(&["mov (%rdi),%eax", "mov %eax,(%rdi)", "mov %cl,%dil"]);
        assert_eq!(store_to_load(&partial, false, Shape::Loop), NONE);
        let call = lines(&["mov (%rbx),%eax", "mov %eax,(%rbx)", "call 0x1000"]);
        assert_eq!(store_to_load(&call, false, Shape::Loop), NONE);
        let a64 = lines(&["ldr w1, [x0]", "str w1, [x0]", "ldr x0, [x2]"]);
        assert_eq!(store_to_load(&a64, true, Shape::Loop), NONE);
        // A compare reads its operands only; an address relative to %rip is not followed.
        let cmp = lines(&["mov (%rdi),%eax", "mov %eax,(%rdi)", "cmp %rsi,%rdi"]);
        assert_eq!(store_to_load(&cmp, false, Shape::Loop), [(1, 0)]);
        let rip = lines(&["mov 0x10(%rip),%eax", "mov %eax,0x10(%rip)"]);
        assert_eq!(store_to_load(&rip, false, Shape::Loop), NONE);
    }

    #[test]
    fn the_memory_operands_are_read() {
        let m = |t: &str| x86_effect(t).memory.map(|m| (m.access, m.address));
        assert_eq!(
            m("vfmadd231ps 0x20(%rdi,%rax,4),%ymm1,%ymm0"),
            Some((Access::Load, "0x20(%rdi,%rax,4)".to_string()))
        );
        assert_eq!(
            m("vmovups %zmm0,(%rdi){%k1}"),
            Some((Access::Store, "(%rdi)".to_string()))
        );
        assert_eq!(
            m("vextracti128 $0x1,%ymm0,0x10(%rsp)"),
            Some((Access::Store, "0x10(%rsp)".to_string()))
        );
        assert_eq!(
            m("cmpl $0x0,0x8(%rdi)"),
            Some((Access::Load, "0x8(%rdi)".to_string()))
        );
        assert_eq!(
            m("add %eax,0x8(%rdi)"),
            Some((Access::LoadStore, "0x8(%rdi)".to_string()))
        );
        assert_eq!(m("lea 0x8(%rdi),%rax"), None);
        assert_eq!(m("nopw 0x0(%rax,%rax,1)"), None);
        assert_eq!(m("vgatherdps %ymm2,(%rdi,%ymm1,4),%ymm0"), None);
        assert_eq!(m("movsb %ds:(%rsi),%es:(%rdi)"), None);
        assert_eq!(m("rep stos %rax,%es:(%rdi)"), None);
        assert!(
            x86_effect("rep stos %rax,%es:(%rdi)")
                .writes
                .contains("rdi")
        );
        assert!(x86_effect("mulx %rsi,%rbx,%rcx").writes.contains("rbx"));
        assert_eq!(
            x86_effect("movzbl (%rsi),%r8d").writes,
            BTreeSet::from(["r8".to_string()])
        );
        let a = |t: &str| aarch64_effect(t).memory.map(|m| (m.access, m.address));
        assert_eq!(
            a("ldp q0, q1, [x1, #32]"),
            Some((Access::Load, "x1,#32".to_string()))
        );
        assert_eq!(
            a("str s0, [x0, x2, lsl #2]"),
            Some((Access::Store, "x0,x2,lsl#2".to_string()))
        );
        assert_eq!(a("ldr q0, [x1], #16"), None);
        assert_eq!(
            aarch64_effect("ldp x3, x4, [sp, #16]!").writes,
            BTreeSet::from(["x3".to_string(), "x4".to_string(), "sp".to_string()])
        );
        assert_eq!(aarch64_effect("str x3, [sp, #16]").writes, BTreeSet::new());
    }

    /// The access of every form below is the one `llvm-mca` 23.1.1 gives the instruction
    /// (its `MayLoad` and `MayStore` of `-instruction-info` on `sapphirerapids`): a load or store
    /// that the simulation does not have would make the patched `llvm-mca` refuse the pair.
    #[test]
    fn the_access_is_the_one_of_llvm_mca() {
        let m = |t: &str| x86_effect(t).memory.map(|m| m.access);
        for store in [
            "kmovw %k1,0x10(%rsp)",
            "kmovq %k1,0x10(%rsp)",
            "fstps 0x8(%rsp)",
            "fstpl -0x80(%rbp)",
            "fstpt 0x8(%rsp)",
            "fistpl 0x8(%rsp)",
            "fisttpl 0x8(%rsp)",
            "fnstcw 0x8(%rsp)",
            "fnstsw 0x8(%rsp)",
            "fbstp 0x8(%rsp)",
            "vextracti32x8 $0x1,%zmm0,0x20(%rsp){%k1}",
            "vextracti64x4 $0x1,%zmm0,0x20(%rsp)",
            "vpcompressd %zmm0,0x20(%rsp){%k1}",
            "sete 0x8(%rsp)",
        ] {
            assert_eq!(m(store), Some(Access::Store), "{store}");
        }
        for load in [
            "kmovw 0x10(%rsp),%k2",
            "flds 0x8(%rsp)",
            "fldcw 0x8(%rsp)",
            "fadds 0x8(%rsp)",
            "mull 0x8(%rsp)",
            "cmpss $0x1,0x8(%rsp),%xmm0",
            "cmpsd $0x1,0x8(%rsp),%xmm0",
            "vpexpandd 0x20(%rsp),%zmm0{%k1}",
        ] {
            assert_eq!(m(load), Some(Access::Load), "{load}");
        }
        for both in [
            "shll 0x8(%rsp)",
            "sarl 0x8(%rsp)",
            "rorl 0x8(%rsp)",
            "rcll 0x8(%rsp)",
            "incl 0x8(%rsp)",
            "shll %cl,0x8(%rsp)",
        ] {
            assert_eq!(m(both), Some(Access::LoadStore), "{both}");
        }
        // Stores that `llvm-mca` simulates without a store: not followed.
        assert_eq!(m("vextracti32x8 $0x1,%zmm0,0x20(%rsp)"), None);
        assert_eq!(m("vextractf64x2 $0x1,%zmm0,0x20(%rsp)"), None);
        // The SSE compares are no string instructions: they write no address register.
        assert!(
            !x86_effect("cmpss $0x1,0x8(%rsi),%xmm0")
                .writes
                .contains("rsi")
        );
        assert!(
            x86_effect("cmpsb %es:(%rdi),%ds:(%rsi)")
                .writes
                .contains("rsi")
        );
        // A mask spill that the iteration reloads: one pair, no pair of the store with itself.
        assert_eq!(
            store_to_load(
                &lines(&[
                    "kmovw %k1,0x10(%rsp)",
                    "kmovw 0x10(%rsp),%k2",
                    "add $0x4,%rdi"
                ]),
                false,
                Shape::Loop
            ),
            [(0, 1)]
        );
    }
}
