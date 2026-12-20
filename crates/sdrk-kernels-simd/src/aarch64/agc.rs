use core::arch::asm;

/// `v` through an empty `asm!` block in a `v` register.
#[inline(always)]
pub(crate) fn keep(v: f32) -> f32 {
    let mut r = v;
    // SAFETY: an empty block: no instruction, no memory, stack or flags.
    unsafe {
        asm!(
            "/* {r:s} */",
            r = inout(vreg) r,
            options(nomem, nostack, preserves_flags)
        );
    };
    r
}
