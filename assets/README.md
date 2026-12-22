# Assets

- `sdrk-logo.png`, `sdrk-logo.webp`: the logo.
- `llvm-mca-23.1.1-sched.patch`, `llvm-mca-23.1.1-move-elim.patch`, `llvm-mca-23.1.1-memdep.patch`:
  the patches of `llvm-mca` 23.1.1 that the cycle simulation uses, applied in this order with
  `patch -p1` in the root of `llvm-project-23.1.1.src` (`.devcontainer/Dockerfile`,
  `.github/workflows/measure.yml`). The header of each says what it changes in `llvm-mca`;
  why SDRk needs them is in [docs/method.md](../docs/method.md#llvm-mca-and-its-patches).
