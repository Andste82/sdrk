# `am_mod`

## Decisions

- **B-am_mod-1 `f64` parameters, checked by the block.** `carrier` and `depth` stay `f64` parameters, as every block parameter, and go to the kernel as `f32` on every call; the block rejects values outside 0 to 1 with `OutOfRange` (config and `set_param`), so the kernel's `InvalidParameter` is never reached.
