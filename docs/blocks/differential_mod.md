# `differential_mod`

## Contract

- `y[n] = y[n - 1] x[n]` for every lane by itself, by the kernel `differential_encode`; `differential_demod` with `reset_on_frame` gives `x` back within the rounding. The output has the width of the input.
- A frame starts with the first step after the construction or a `reset` and with every step whose tag has the frame-start bit. `y[n - 1]` is then the start step: ones, or `reference`, one finite value per lane.
- `start` `ones`: step for step, every tag unchanged. `start` `reference`: the reference is written in front of the first step of a frame, bit for bit, with the tag `0x8000_0000`; the steps behind it carry their index in the output frame, counted from 1 and at most 65 535, without the frame-start bit. The bits of a tag that have no meaning pass unchanged.
- Timing: delay 0; ratio 1 and `Constant`, with `start` `reference` `Variable` and the ratio of B-differential_mod-3. Step `n` maps to its own output step, behind the reference; a reference step lies at the first step of its frame. Storage: one step, with `start` `reference` two.

## Decisions

- **B-differential_mod-1 The reference symbol of a transmission comes from the differential encoder, not from `subcarrier_map`.** It is the start step of the recursion, so the encoder needs its values in any case. `subcarrier_map` places data only: it needs no second table and its `frame_len` counts the steps with data. A receiver that compares each step with the one before it finds the first data step of a frame behind the reference.
- **B-differential_mod-2 `reference` has one value per lane, in the order of the lanes.** That is the order that `ifft` reads and the start step that the kernel takes. A table by carrier would need `active` and `permutation` here too. The reference of a transmission goes to the lanes by the rule of the data: carrier `k` on lane `k mod W`.
- **B-differential_mod-3 The rate counts the reference steps where the length of a frame is known.** The lane stream says how many steps a frame has (`with_frame`): `F` steps give `F + 1` outputs, which is the exact ratio, and the index mapping counts the reference steps to come as well as those written. Without the number the ratio is 1, a lower bound, and the mapping knows only the reference steps written so far. A frame cut short shows itself only at the next frame start.
- **B-differential_mod-4 The reference waits for the first step behind it.** Without that step nothing says that a frame follows, so the output never ends with a reference step alone unless the room ends there.
- **B-differential_mod-5 A reference beside `start` `ones` is `InvalidParameter`.** A table without an effect would hide the mistake.
