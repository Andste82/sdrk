//! The fast information channel of DAB from end to end:
//!
//! - every FIG table on random groups, written by the encoder of the suite and read by `parse`
//!   (seed 962);
//! - an ensemble with a reconfiguration through `dab_demod` into `DabService` without noise (seed
//!   964);
//! - the rate of blocks with a correct CRC in noise and multipath (seed 965): at least 99 % at
//!   Es/N0 = 10 dB.
//!
//! `SDRK_DAB_RECORDING=<cu8 file at 2.048 MS/s>` with `--ignored --nocapture` prints the ensemble
//! of a recording.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::format_push_string,
    clippy::format_collect,
    clippy::single_match_else,
    clippy::print_stderr
)]

#[path = "common/sync.rs"]
mod sync;

use num_complex::Complex64;
use sdrk_blocks::{
    Block, DabAudio, DabDemodBlock, DabDemodConfig, DabEvent, DabFicDecodeBlock,
    DabFicDecodeConfig, DabProtection, DabService, Packet, PacketFlags,
};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::bit_fields::{Kind, Table, parse};
use sdrk_proto::dab::{CIF_BITS, EepProfile, FIB, FIC_FIELD, FRAME_BITS, MODE_I};
use sdrk_suite::VecStorage;
use sdrk_suite::dab::{
    self, Ensemble, EnsembleAudio, EnsembleProtection, EnsembleService, EnsembleSource,
    Reconfiguration,
};
use sdrk_suite::dab_fig::Node;
use sdrk_testkit::Pcg32;
use sdrk_testkit::impair::{Awgn, ChannelChain, FrequencyOffset, Multipath};
use sync::{FS, narrow, sigma, through, wide};

fn texts(data: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    parse(&FIB, data, &mut |j| {
        assert!(j.as_bytes().len() <= 256);
        out.push(String::from_utf8(j.as_bytes().to_vec()).unwrap());
    });
    out
}

/// Random fields for a table; the texts that `parse` has to give for them go to `want`, each
/// behind the fields `head` of the tables around it.
struct Random {
    rng: Pcg32,
    want: Vec<String>,
}

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.rng.next_u32() % n
    }

    /// A group by the table `table` with the numbers `fixed` chosen.
    fn fields(
        &mut self,
        table: &Table,
        node: &mut Node,
        head: &mut String,
        scope: &mut Vec<(&'static str, u32)>,
        fixed: &[(&str, u32)],
    ) -> bool {
        use sdrk_proto::bit_fields::{Count, Length};
        let mut given = false;
        for e in table.elements {
            let of = |scope: &[(&str, u32)], name: &str| {
                scope.iter().rev().find(|s| s.0 == name).unwrap().1
            };
            match e.kind {
                Kind::Uint | Kind::Bool | Kind::Reserved => {
                    let all = u32::MAX >> (32 - e.bits);
                    let v = match fixed.iter().find(|f| f.0 == e.name) {
                        Some(f) => f.1,
                        // The lengths follow from the bytes.
                        None if ["len", "data_len", "clusters"].contains(&e.name) => 0,
                        None if ["components", "applications"].contains(&e.name) => self.below(3),
                        None => self.rng.next_u32() & all,
                    };
                    scope.push((e.name, v));
                    *node = std::mem::take(node).uint(e.name, v);
                    if e.kind == Kind::Bool {
                        head.push_str(&format!(",\"{}\":{}", e.name, v != 0));
                    } else if e.kind == Kind::Uint || v != 0 {
                        head.push_str(&format!(",\"{}\":{v}", e.name));
                    }
                }
                Kind::Bytes(length) => {
                    let n = match length {
                        Length::Fixed(n) => n as u32,
                        Length::Field(_) => self.below(4),
                        Length::Rest => self.below(8),
                    };
                    let b: Vec<u8> = (0..n).map(|_| self.rng.next_u32() as u8).collect();
                    let hex: String = b.iter().map(|b| format!("{b:02x}")).collect();
                    *node = std::mem::take(node).bytes(e.name, &b);
                    if let Length::Field(name) = length {
                        *head = head.replace(&format!("\"{name}\":0"), &format!("\"{name}\":{n}"));
                    }
                    head.push_str(&format!(",\"{}\":\"{hex}\"", e.name));
                }
                Kind::Text { .. } => {
                    let n = 1 + self.below(4);
                    let text: String = (0..n)
                        .map(|_| ['a', 'Z', '7', 'é', 'ß'][self.below(5) as usize])
                        .collect();
                    *node = std::mem::take(node).text(e.name, &text);
                    head.push_str(&format!(",\"{}\":\"{text}\"", e.name));
                }
                Kind::Include(t) => given |= self.fields(t, node, head, scope, fixed),
                Kind::Optional { when, table } => {
                    if of(scope, when) != 0 {
                        given |= self.fields(table, node, head, scope, fixed);
                    }
                }
                Kind::Switch { on, cases, other } => {
                    let v = of(scope, on);
                    match cases.iter().find(|c| c.0 == v).map(|c| c.1).or(other) {
                        Some(t) => given |= self.fields(t, node, head, scope, fixed),
                        None => {
                            let b = [self.rng.next_u32() as u8; 2];
                            *node = std::mem::take(node).bytes("raw", &b);
                            head.push_str(&format!(",\"raw\":\"{0:02x}{0:02x}\"", b[0]));
                        }
                    }
                }
                Kind::Nested { table, .. } => {
                    given |= self.fields(table, node, head, scope, fixed);
                }
                Kind::Repeat { count, table } => {
                    let n = match count {
                        Count::Field(name) => of(scope, name),
                        Count::UntilEnd { .. } => 1 + self.below(2),
                    };
                    for _ in 0..n {
                        let (mut item, mut text) = (Node::new(), head.clone());
                        let mark = scope.len();
                        if !self.fields(table, &mut item, &mut text, scope, fixed) {
                            self.want.push(text);
                        }
                        scope.truncate(mark);
                        *node = std::mem::take(node).item(item);
                        given = true;
                    }
                }
                other => panic!("{other:?}"),
            }
        }
        given
    }
}

#[test]
fn random_groups_of_every_table_are_read_as_they_were_written() {
    let mut r = Random {
        rng: Pcg32::new(962, 1),
        want: Vec::new(),
    };
    // Type 7 and the extension 31 of type 0 have no table.
    let mut kinds: Vec<(u32, u32)> = [0, 1, 2, 3, 10, 13, 17, 18, 19, 31]
        .map(|e| (0, e))
        .to_vec();
    for t in [1, 2] {
        kinds.extend([0, 1, 4, 5, 6, 7].map(|e| (t, e)));
    }
    kinds.push((7, 0));
    let (mut groups, mut long) = (0, 0);
    for (kind, ext) in kinds {
        for _ in 0..300 {
            r.want.clear();
            let Kind::Repeat { table, .. } = FIB.elements[0].kind else {
                panic!()
            };
            let (mut node, mut head) = (Node::new(), String::new());
            let given = r.fields(
                table,
                &mut node,
                &mut head,
                &mut Vec::new(),
                &[("type", kind), ("ext", ext)],
            );
            if !given {
                r.want.push(head);
            }
            let bytes = Node::new().item(node).encode(&FIB);
            if bytes.len() > 30 {
                long += 1;
                continue;
            }
            let len = format!("\"len\":{}", bytes.len() - 1);
            let want: Vec<String> = (r.want.iter())
                .map(|t| format!("{{{}}}", t[1..].replacen("\"len\":0", &len, 1)))
                .collect();
            assert_eq!(texts(&bytes), want, "type {kind}/{ext}: {bytes:02x?}");
            groups += 1;
        }
    }
    assert!(
        groups > 5000 && long < 1000,
        "{groups} groups, {long} too long"
    );
}

fn audio(subchid: u32, start_cu: u32, size: u32, level: u32, ascty: u32) -> EnsembleAudio {
    EnsembleAudio {
        subchid,
        start_cu,
        protection: EnsembleProtection::Eep {
            option: 0,
            level,
            size,
        },
        ascty,
    }
}

fn service(sid: u32, label: &str, pty: u32, components: Vec<EnsembleAudio>) -> EnsembleService {
    EnsembleService {
        sid,
        label: label.into(),
        pty,
        components,
    }
}

fn ensemble() -> Ensemble {
    let uep = EnsembleAudio {
        protection: EnsembleProtection::Uep(26),
        ..audio(3, 200, 0, 0, 0)
    };
    Ensemble {
        eid: 0x10BC,
        label: "SDRk Ensemble".into(),
        services: vec![
            service(0xD210, "Radio Eins", 10, vec![audio(5, 54, 72, 2, 63)]),
            service(0xD220, "Größe 2", 1, vec![uep]),
            service(
                0xD230,
                "Kultur",
                7,
                vec![audio(8, 300, 96, 1, 63), audio(9, 396, 24, 2, 63)],
            ),
        ],
    }
}

/// The soft bits and the packets of `dab_demod` over `x`.
fn demodulate(x: &[C32], chunk: usize) -> (DabDemodBlock<VecStorage>, Vec<f32>, Vec<Packet>) {
    let mut demod =
        DabDemodBlock::new(&DabDemodConfig::default(), dab::rate(), &mut VecStorage).unwrap();
    let (mut bits, mut packets) = (Vec::new(), Vec::new());
    let (mut buf, mut room) = (vec![0.0; 4096], vec![Packet::EMPTY; 64]);
    let mut at = 0;
    loop {
        let end = (at + chunk).min(x.len());
        let p = demod.process(&x[at..end], (&mut buf, &mut room)).unwrap();
        bits.extend_from_slice(&buf[..p.produced]);
        packets.extend_from_slice(&room[..demod.produced_packets()]);
        at += p.consumed;
        if at == x.len() && p.produced == 0 && demod.produced_packets() == 0 {
            return (demod, bits, packets);
        }
    }
}

/// The table of `s` in the form of the source, without the components that are not audio.
fn table_of(s: &DabService<VecStorage>) -> Vec<EnsembleService> {
    s.services()
        .map(|e| EnsembleService {
            sid: e.sid,
            label: e.label.into(),
            pty: e.programme_type.unwrap(),
            components: s
                .audio(e.sid)
                .map(|a| EnsembleAudio {
                    subchid: a.subchid.into(),
                    start_cu: a.start_cu,
                    protection: match a.protection {
                        DabProtection::Uep(i) => EnsembleProtection::Uep(i.into()),
                        DabProtection::Eep(p) => {
                            let i = EepProfile::ALL.iter().position(|q| *q == p).unwrap() as u32;
                            EnsembleProtection::Eep {
                                option: i / 4,
                                level: i % 4,
                                size: a.size_cu,
                            }
                        }
                    },
                    ascty: if a.audio == DabAudio::Aac { 63 } else { 0 },
                })
                .collect(),
        })
        .collect()
}

fn sorted(mut s: Vec<EnsembleService>) -> Vec<EnsembleService> {
    s.sort_by_key(|s| s.sid);
    s
}

#[test]
fn the_service_table_equals_the_ensemble_and_follows_its_reconfiguration() {
    const FRAMES: usize = 40;
    // The third CIF of a frame, behind the overflow of the lower and the whole counter.
    const AT: u32 = 18;
    let before = ensemble();
    let mut after = before.services.clone();
    after[0].components = vec![audio(5, 120, 48, 2, 63)];
    after.remove(1);
    let change = Reconfiguration {
        at: AT,
        services: after.clone(),
    };
    let first = 4928;
    let mut source = EnsembleSource::new(964, before.clone(), Some(change), first);
    let (mut x, mut sent) = (Vec::new(), Vec::new());
    for _ in 0..FRAMES {
        let f = source.next_frame();
        x.extend(f.frame.samples);
        sent.push((f.cif, f.fibs, f.frame.bits));
    }
    let (demod, bits, packets) = demodulate(&x, 5000);

    assert!(demod.fibs() >= 12 * (FRAMES as u64 - 3), "{}", demod.fibs());
    assert_eq!(demod.fibs(), demod.fibs_ok());
    // The frame of the first bit.
    let skipped = sent
        .iter()
        .position(|s| {
            let same = |(soft, &bit): (&f32, &bool)| (*soft > 0.0) == bit;
            bits.iter().take(FRAME_BITS).zip(&s.2).all(same)
        })
        .expect("the first frame of the output was sent");
    for (k, soft) in bits.chunks_exact(FRAME_BITS).enumerate() {
        let wrong = (soft.iter().zip(&sent[skipped + k].2)).filter(|(s, b)| (**s > 0.0) != **b);
        assert_eq!(wrong.count(), 0, "frame {k}");
    }
    // The texts are those of the blocks that were sent.
    let groups: Vec<&Packet> = (packets.iter())
        .filter(|p| !p.data().starts_with(b"{\"frame\""))
        .collect();
    let mut at = 0;
    for (k, (_, fibs, _)) in sent.iter().skip(skipped).enumerate() {
        for (i, fib) in fibs.chunks_exact(32).enumerate() {
            let index = (k * FRAME_BITS + i / 3 * 2304) as u64;
            for text in texts(&fib[..30]) {
                let Some(p) = groups.get(at) else { break };
                assert_eq!(
                    (p.index, p.flags, p.data()),
                    (index, PacketFlags::CRC_OK, text.as_bytes())
                );
                at += 1;
            }
        }
    }
    assert_eq!(at, groups.len());
    // Every block that was decoded has given its texts.
    let blocks = demod.fibs() as usize;
    let all: usize = (sent[skipped..]
        .iter()
        .flat_map(|s| s.1.chunks_exact(32))
        .take(blocks))
    .map(|fib| texts(&fib[..30]).len())
    .sum();
    assert!(all > 300, "{all} texts");
    assert_eq!(at, all);

    let mut table = DabService::new(&mut VecStorage).unwrap();
    table.select_label("Radio Eins").unwrap();
    let (mut events, mut whole) = (Vec::new(), None);
    for p in &packets {
        table.update(p).unwrap();
        while let Some(e) = table.next_event() {
            if e == DabEvent::Complete && whole.is_none() {
                whole = Some(sorted(table_of(&table)));
            }
            if e != DabEvent::Changed {
                events.push(e);
            }
        }
    }
    assert_eq!(table.ensemble_id(), Some(0x10BC));
    assert_eq!(table.ensemble_label(), "SDRk Ensemble");
    assert_eq!(whole, Some(before.services));
    assert_eq!(sorted(table_of(&table)), after);
    assert!(table.is_complete());
    // The frame of the count AT, and in it the third CIF.
    let frame = sent.iter().position(|s| s.0 == AT - 2).unwrap() - skipped;
    let index = (frame * FRAME_BITS + FIC_FIELD.length + 2 * CIF_BITS) as u64;
    let [
        DabEvent::Selected(Some(old)),
        DabEvent::Complete,
        DabEvent::Reconfigured {
            index: got,
            cif: AT,
        },
        DabEvent::Selected(Some(new)),
        DabEvent::Complete,
    ] = events[..]
    else {
        panic!("{events:?}");
    };
    assert_eq!(got, index);
    assert_eq!((old.start_cu, old.size_cu, old.kbps()), (54, 72, 96));
    assert_eq!((new.start_cu, new.size_cu, new.kbps()), (120, 48, 64));
}

/// The part of the blocks with a correct CRC over `frames` frames at `es_n0_db`, and the number
/// of blocks.
fn crc_rate(es_n0_db: f64, paths: bool, frames: usize) -> (f64, u64) {
    let mut source = EnsembleSource::new(965, ensemble(), None, 0);
    let mut x = Vec::new();
    for _ in 0..frames {
        x.extend(wide(&source.next_frame().frame.samples));
    }
    let mut chain = ChannelChain::new();
    let mut power = 1.0;
    if paths {
        // The network of the tests of `ofdm_sync`: 8 paths within 200 us.
        let network = Multipath::single_frequency_network(8, 410, 965).unwrap();
        power = network.response().iter().map(Complex64::norm_sqr).sum();
        chain = chain.with(network);
    }
    let mut chain = chain
        .with(FrequencyOffset::new(1234.0, FS).unwrap())
        .with(Awgn::new(sigma(es_n0_db, power), 965).unwrap());
    let y = narrow(&through(&x, &mut chain));
    let (demod, _, _) = demodulate(&y, 1 << 16);
    (
        demod.fibs_ok() as f64 / demod.fibs().max(1) as f64,
        demod.fibs(),
    )
}

#[test]
fn at_10_db_99_percent_of_the_blocks_are_correct() {
    let runs: Vec<(f64, bool)> = [6.0, 7.0, 8.0, 10.0, 12.0]
        .iter()
        .flat_map(|&db| [(db, false), (db, true)])
        .collect();
    let rates: Vec<(f64, u64)> = std::thread::scope(|s| {
        let all: Vec<_> = (runs.iter())
            .map(|&(db, paths)| s.spawn(move || crc_rate(db, paths, 30)))
            .collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for ((db, paths), (rate, fibs)) in runs.iter().zip(&rates) {
        eprintln!("Es/N0 {db} dB, multipath {paths}: {rate:.4} of {fibs} blocks");
        if *db >= 10.0 {
            assert!(
                *rate >= 0.99 && *fibs >= 12 * 25,
                "{db} dB: {rate} of {fibs}"
            );
        }
    }
}

#[test]
fn a_block_with_a_wrong_crc_gives_no_text() {
    let mut source = EnsembleSource::new(964, ensemble(), None, 0);
    let mut fibs = source.next_frame().fibs;
    // One wrong bit in the second block of the second CIF.
    fibs[4 * 32 + 7] ^= 0x10;
    let soft: Vec<f32> = (dab::encode_fic(&fibs).iter())
        .map(|&b| if b { 1.0 } else { -1.0 })
        .collect();
    let rate = Rate::hz(2_400_000).unwrap();
    let mut b = DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate, &mut VecStorage);
    let b = b.as_mut().unwrap();
    let start = [Packet::new(0, PacketFlags::NONE, &[]).unwrap()];
    let mut out = vec![Packet::EMPTY; 400];
    let p = b.process((&soft, &start), &mut out).unwrap();
    assert_eq!((p.consumed, b.consumed_packets()), (FIC_FIELD.length, 1));
    assert_eq!((b.fibs(), b.fibs_ok()), (12, 11));
    let want: Vec<String> = (fibs.chunks_exact(32).enumerate())
        .filter(|(i, _)| *i != 4)
        .flat_map(|(_, f)| texts(&f[..30]))
        .collect();
    let got: Vec<&[u8]> = out[..p.produced].iter().map(Packet::data).collect();
    assert_eq!(got, want.iter().map(String::as_bytes).collect::<Vec<_>>());
}

#[test]
#[ignore = "needs a recording: SDRK_DAB_RECORDING=<cu8 file at 2.048 MS/s>"]
fn a_recording_gives_its_ensemble() {
    let path = std::env::var("SDRK_DAB_RECORDING").expect("SDRK_DAB_RECORDING");
    let bytes = std::fs::read(path).unwrap();
    let level = |v: u8| (f32::from(v) - 127.5) / 127.5;
    let x: Vec<C32> = (bytes.chunks_exact(2))
        .map(|b| C32::new(level(b[0]), level(b[1])))
        .collect();
    let (demod, _, packets) = demodulate(&x, 1 << 16);
    eprintln!(
        "{:.1} s, {} blocks, {:.2} % with a correct CRC",
        x.len() as f64 / MODE_I.frame_len() as f64 * 0.096,
        demod.fibs(),
        100.0 * demod.fibs_ok() as f64 / demod.fibs().max(1) as f64
    );
    let mut table = DabService::new(&mut VecStorage).unwrap();
    for p in &packets {
        table.update(p).unwrap();
    }
    eprintln!("{:#06x?} {}", table.ensemble_id(), table.ensemble_label());
    for s in table.services() {
        let audio: Vec<String> = (table.audio(s.sid))
            .map(|a| format!("{} kbit/s {:?} {:?}", a.kbps(), a.audio, a.protection))
            .collect();
        eprintln!("{:#06x} {:<16} {}", s.sid, s.label, audio.join(", "));
    }
    assert!(demod.fibs_ok() > 0, "an ensemble in the recording");
}
