# Hy4.1-flash

Tencent's Hy4.1-flash: the same 42-layer, 3072-wide sparse-MLLA shape as
[Hy4-flash](hy4-flash.md), so it runs on the same `hy4flash` engine path, and its drafter is
DFly2.1: seven drafts from the anchor, a rank-128 logit correction instead of the hidden
correction, and the target head read over the whole vocabulary.

**The drafting is experimental in this fork.** Plain decode is the default until this note
lifts: `--spec 0` and prompt lookup off, since lookup verifies the same unequal rows
(`--spec 8` turns drafting back on). The drafter itself passes the GPU parity suite
(`hy4flash_dfly_parity`, all widths) and accepts 30/41 first drafts (73%) on a 48-token
prose prompt. What is not ready is the multi-row verify path: this fork's windowed decode
is not bit-equal to single-token decode on the NVFP4 pack (row logits differ by up to ~1.4
regardless of the window width), so a near-tie pick can flip and take the continuation with
it. `--spec > 0` on this pack therefore trades a little answer fidelity for speed.

The root cause is not confirmed yet. Candidates: the expert tier's CPU/VRAM home assignment
(26% of this run's lookups served from the CPU pool; upstream's own notes name the first
changed logits when only GPU expert capacity changes) and the shared MLA attention rows,
which upstream made row-equal in `mla_rows.cuh` and this fork's Ada kernels have not taken.
The decisive pin test (all experts on one side, `--diag-tier-vram 0`) is refused by the
engine on this pack: a token routes to 16 experts and none fits beside the dense weights.
Porting the row-equality work is the likely fix; until its scope is proven, this note stands.

## Pack

The NVFP4 pack carries the drafter and needs no extra files:

```
basalt serve --model Hy4.1-flash-NVFP4.basalt
```

`--kv` takes `fp16` (default), `fp8` and `f32`, as on Hy4-flash. Plain decode is the default
here: drafting and prompt lookup stay off until the note above lifts. `--spec 8` turns the
DFly2.1 drafter on (`--suffix-draft` alone does not open windows on this pack while the note
stands - it verifies the same rows).

## Status

| Check | Result |
| --- | --- |
| Pack load, `--spec 0` greedy stream | runs; the engine's own tests pass |
| Drafter block parity (fake weights, widths 1-7) | picks decisive and equal, confidence within 5e-3 |
| First-draft acceptance on prose | 30/41 (73%) |
| Verify vs plain decode, drafter unloaded | 10 of 12 window-row logits differ (max abs 0.83); near-tie picks flip: 1 of 29 prose, 0 of 48 token-prompt |

The flipped pick comes from the verify-path inequality above, not from the drafter. With the drafter unloaded (`--spec-oracle` teacher runs - the engine does not load it when an oracle drafts the windows), 10 of 12 window-row logits still differ from single-token decode (max abs 0.83, the argmax holding on both), and the teacher's picks differ from plain decoding on 1 of 29 prose tokens and 0 of 48 token-prompt tokens.
