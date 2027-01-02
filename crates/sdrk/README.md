# sdrk

Software-defined radio kernels, blocks and pipelines for desktops, browsers and microcontrollers, as one dependency. This crate re-exports the crates of SDRk and has no code of its own: the kernels are at the root (`Sdrk` runs every kernel on the fastest path of the platform; the kernel traits in `kernels`, the sample types, `backend_for`, `SIMD_BACKEND`), the device interface is `io`, and every other crate is a module under its name without the prefix `sdrk-`.

| Feature | Module | Crate |
| --- | --- | --- |
| `simd` (default) | — | the SIMD paths of the kernels |
| `relaxed-simd` | — | relaxed SIMD multiply-add on wasm32 |
| `std` | — | run-time detection of the SIMD level, and the `std` parts of the crates below |
| `blocks` | `blocks`, `proto` | `sdrk-blocks`, `sdrk-proto` |
| `pipeline` | `pipeline` (and those of `blocks`) | `sdrk-pipeline` |
| `files` | `io_files` | `sdrk-io-files` |
| `rtlsdr` | `io_rtlsdr` | `sdrk-io-rtlsdr` |
| `hackrf` | `io_hackrf` | `sdrk-io-hackrf` |
| `espiq` | `io_espiq` | `sdrk-io-espiq` |
| `audio` | `audio` | `sdrk-audio` |
| `soundcard` | `audio_soundcard` (and `audio` with `std`) | `sdrk-audio-soundcard` |
| `testkit` | `testkit` | `sdrk-testkit` |
| `virtual` | `io_virtual` (and `testkit`) | `sdrk-io-virtual` |

The static tables of the SIMD backend (`fft-tables`, `nco-tables`) have no switch here: `sdrk-kernels` enables them on every target that builds the backend.

With its default features the crate is `no_std` and heap-free and builds for microcontrollers; `blocks`, `audio`, `testkit` and `virtual` keep it so, `pipeline`, `files`, `soundcard` and the drivers need the standard library.

```rust
use sdrk::{kernels::basic::Scale, Sdrk, C32};
let mut out = [C32::default()];
Sdrk.scale(&[C32::new(2.0, 4.0)], &mut out, 0.5)?;
assert_eq!(out[0], C32::new(1.0, 2.0));
# Ok::<(), sdrk::Error>(())
```
