# Design: TurboQuant KV formats for Basalt (`--kv turbo2/3/4`)

Status: implemented in v0.3.11: `--kv turbo3` (K+V turbo3, 400 B/cell) on Qwen4exp (Qwen3.8-Flash-Next and Qwen4-35B-A3B); T0 CPU study and T1 real-key study below, T2/T3 implemented and verified on the official pack
Source: arXiv 2504.19874 (TurboQuant, ICLR 2026) via **TheTom/llama-cpp-turboquant** (MIT, 2.4k
stars, active Nov 2026). Basalt upstream is MIT → license-clean merge. Do NOT take code from
0xSero/turboquant (GPL-3.0).

## 1. What the study on the Pi actually showed

`tests/kernels/kv_turbo_parity.cpp` (run: `g++ -O2 -std=c++17 -I include ... && ./parity`)
compares the ported turbo2/3/4 against Basalt's existing tiers on Qwen4exp geometry
(head_dim 256 = two 128-groups, f32 arithmetic, 8192 keys × 3 synthetic distributions
— isotropic / mild / strong channel-spread heavy-tailed). cos is the whole-row cosine,
logit RMSE/sd is attention-score noise (the number that matters for retrieval).

Findings (all real outputs, no cherry-pick):

1. **The codebook is real**: turbo3 (3.125 b/v) beats a same-size uniform 3-bit per-128 grid by
   20-30% relative MSE, everywhere.
2. **The rotation is essential**: the same codebook WITHOUT rotation degrades gracefully on
   isotropic keys but collapses on channel-spread keys (relMSE 0.34, logit noise 0.65 sd,
   worst-row cos 0.63). This validates the WHT-first design and predicts InnerQ-style
   equalization helps real keys further.
3. **But Basalt's existing `--kv q4_0` (fwht256 + per-32 absmax) is strong**: turbo4 at 4.125 b/v
   does NOT beat q4_0 at 4.5 b/v on per-key MSE (1.2e-2 vs 7.5e-3) — per-32 absmax blocks are
   finer than per-128 norms. At ≥4 bits, Basalt needs nothing.
4. **The genuine gap is sub-4-bit**: Basalt jumps 4.5 → 8.0 b/v today. Turbo3 adds a working
   3.125 tier: per-cell Qwen4exp bytes 576 (q4) → **400 (K+V turbo3)** or **488 (K turbo3 + V q4)**
   — ~1.44x more context in the same VRAM/RAM at measured logit noise 0.17 sd. Turbo2 (2.125 b/v,
   272 B/cell, logit noise 0.32 sd) is plausible for the HOST tier / parked conversations only.
5. Caveat inherited from before: synthetic surrogate, not captured keys. T1 must rerun on real
   K rows (the capture hook is the same one `kv_reposition` P1 builds — shared prerequisite).

## 1b. T1 - real captured keys (PC, 4080, 2026-12-14)

Capture (temporary env-gated hook in `prefill/qsa.cpp`, first QSA layer `qsa_index == 0`, reverted
after the run): model `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt`, `--kv int8`, a 745-token
English prose prompt at `pos0 = 0`; dumped the K rows around `norm_rope` (BF16: pre-norm, post-rope),
the norm gamma (`attn_k_norm.weight`) and the V rows (post-projection, un-normed, un-rotated).
1490 rows = 745 tokens x 2 K heads, dim 256, n_rot 64 (theta 1e7, pairs (p, p+32)).

Reconstruction check: RMS(x)*gamma from the captured pre-norm rows, then the engine's rope
(theta_scale = 1e7^(-2/64), pos = token index) vs the engine's captured post-rope rows:
cos mean 0.999999, min 0.999998, max |diff| 0.0156 (BF16 ulp) - the CPU pre-RoPE form is exact.

Real keys, POST-RoPE (what today's cache stores), 1490 rows:

| format | b/v | cos mean/min | relMSE | logit RMSE/sd |
| --- | ---: | --- | ---: | ---: |
| int8@64 | 8.030 | 0.99998 / 1.0000 | 3.36e-05 | 0.0058 |
| fwht+q4_0 | 4.500 | 0.99562 / 0.9894 | 8.80e-03 | 0.0938 |
| fwht+q8_0 | 8.500 | 0.99999 / 1.0000 | 2.86e-05 | 0.0054 |
| fwht+uni3 | 3.125 | 0.97752 / 0.9523 | 4.56e-02 | 0.2135 |
| codebook-norot | 3.125 | 0.98336 / 0.9626 | 3.33e-02 | 0.1824 |
| turbo2 | 2.125 | 0.94102 / 0.9145 | 1.18e-01 | 0.3436 |
| turbo3 | 3.125 | 0.98313 / 0.9733 | 3.37e-02 | 0.1837 |
| turbo4 | 4.125 | 0.99105 / 0.9789 | 1.79e-02 | 0.1339 |
| turbo3@64 | 3.250 | 0.98349 / 0.9704 | 3.30e-02 | 0.1817 |
| turbo4@64 | 4.250 | 0.99139 / 0.9770 | 1.72e-02 | 0.1312 |

Real keys, PRE-RoPE (post QK-norm, before rope): turbo3 3.46e-02 / 0.1861; fwht+q4_0 9.26e-03;
fwht+uni3 4.63e-02; codebook-norot 3.36e-02; turbo4 1.90e-02; turbo3@64 3.51e-02.
Real V rows (un-normed, un-rotated): turbo3 3.32e-02 / 0.1821; fwht+q4_0 8.64e-03;
fwht+uni3 4.41e-02; codebook-norot 4.67e-02; turbo4 1.73e-02; turbo3@64 3.26e-02.

What T1 changed in the findings:

1. The synthetic surrogate was accurate for turbo3 on real keys (3.37e-02 / 0.1837 vs 3.39e-02 /
   0.1843 on the synthetic strong-spread set; pre-RoPE 3.46e-02).
2. Finding 3 holds: q4_0 (4.500 b/v, 8.80e-03) still beats turbo4 (4.125 b/v, 1.79e-02) on per-key
   MSE for K and V alike - no >= 4-bit turbo tier is warranted.
3. The codebook still beats uniform 3-bit at the same size by ~26% relMSE (3.37e-02 vs 4.56e-02).
4. Rotation on real K is NEUTRAL, not essential: codebook-norot 3.33e-02 vs turbo3 3.37e-02
   (pre-RoPE 3.36e-02 vs 3.46e-02). Real K rows are post-QK-norm and near-isotropic, so the
   synthetic spread collapse (dist C, 0.34) does not appear; no InnerQ headroom is visible on K.
   On V rows (un-normed) rotation DOES matter: norot 4.67e-02 vs turbo3 3.32e-02. Keep the rotation
   in the format (fork-exact, protects the un-normed side, zero layout cost).
5. Group size DECISION: keep 128 (fork-exact). Per-64 with a recalibrated N(0, 1/64) codebook
   (table x sqrt(2), 64-point rotation) is within +/-2% relMSE of per-128 (K post 3.30e-02 vs
   3.37e-02; K pre 3.51e-02 vs 3.46e-02; V 3.26e-02 vs 3.32e-02) and costs 4% more bytes
   (52 vs 50 B per 128; K+V 416 vs 400 B/cell). Not worth the deviation.
6. Pre-RoPE storage gives no quantisation accuracy gain at turbo3 (3.46e-02 pre vs 3.37e-02 post):
   the reposition port's case remains rotate-once idempotency, not accuracy.
7. V at turbo3 is as good as K (3.32e-02): K+V turbo3 (400 B/cell) stays the primary candidate;
   T2 still compares it against K turbo3 + V q4_0 (488) on needle/bench.

Comparison table, v0.3.10 tiers vs the turbo port (real keys, official pack; bytes/cell = K+V of
2 heads x 256; capacity = relative cells at the same KV VRAM vs int8):

| configuration | bytes/cell | capacity vs int8 | K logit noise | status |
| --- | ---: | ---: | ---: | --- |
| fp16 | 2048 | 0.52x | 0 | v0.3.10 |
| int8 | 1056 | 1.00x | 0.0058 | v0.3.10 |
| k8v5 | 928 | 1.14x | 0.0054 | v0.3.10 |
| k8v4 | 816 | 1.29x | 0.0058 | v0.3.10 |
| q4_0 | 576 | 1.83x | 0.0938 | v0.3.10 |
| K turbo3 + V q4_0 | 488 | 2.16x | 0.1837 | T2 target |
| K turbo3 + V turbo4 | 464 | 2.28x | 0.1837 | T2 target |
| K+V turbo3 | 400 | 2.64x | 0.1837 | v0.3.11 |
| K+V turbo2 | 272 | 3.88x | 0.3437 | host tier candidate |

Official pack confirmation (same day): `C:\basalt-ada\models\Qwen4-35B-A3B-NVFP4.basalt` (the
jesdga `main` 32.02 GiB one-copy download, official weights) reproduced the table to within
displayed precision - post-RoPE turbo3 3.37e-02 / 0.1837, codebook-norot 3.33e-02, fwht+q4_0
8.79e-03, turbo4 1.79e-02, turbo3@64 3.30e-02; pre-RoPE turbo3 3.46e-02; V turbo3 3.32e-02,
q4_0 8.65e-03. The conclusions do not depend on the Unbound weights.

Implemented result (v0.3.11, official `Qwen4-35B-A3B-NVFP4.basalt` pack, 262144 context): `--kv turbo3`
runs at 6026 / 8556 / 8736 tok/s prefill at 8K / 16K / 32K and 178 / 433 / 142 tok/s decode (conv / struct / prose),
with 1.42 GiB KV (400 B/cell/layer) and KLD 0.0544 on the 5,100-row wikitext check against int8's 0.0293.
Full A/B table: [Qwen4 guide](../models/qwen4-35b-a3b.md#kv-speed-and-memory-ab-v0310-to-v0311).

Host artifacts (PC scratch, not in the repo): captured rows + t1 study program
`scratch/turboquant/{capture/, t1_study.cpp, t1_real_keys.txt}`; the parity studies build natively
with MSVC (`kv_turbo_parity.cpp`, `kv_reposition_parity.cpp`), no CUDA.

## 2. File-to-file port map

| TheTom fork (MIT) | role | Basalt target |
| --- | --- | --- |
| `ggml/src/ggml-common.h` `block_turbo2/3/4_0` | layouts | `include/basalt/kernels/kv_turbo.hpp` (DONE here: identical byte sizes 34/50/66 B per 128-group) |
| `ggml/src/ggml-turbo-quant.c` | CPU reference: norm → rotate → centroid → **corrected norm** | DONE here as `tq_quantize_group/tq_dequant_group` templates (host/device inline) |
| `ggml/src/ggml-cuda/turbo-quant.cuh` | CUDA constants + device fns (signs seed 42) | DONE as constants in the header; kernels: new `src/kernels/kv_turbo.cu` beside `kv_q4.cu` |
| `ggml/src/ggml-cuda/turbo-innerq.cuh` | optional per-channel RMS equalization (calibrated, auto-off when balanced) | T4, optional |
| `set_rows` turbo path | append-time quantize | `kv_append_turbo_step(k_tq, v_tq, page_table, step, kcur, vcur, ...)` — exact shape of `kv_append_q4_step` (kv_q4.hpp); reuse its `fwht` call site: Basalt already feeds pre-rotated cells; turbo rotates per 128-half instead |
| `fattn-mma-turbo.cuh` + dkq128/dkq256 instances | tensor-core attention reading packed K | Basalt's QSA decode/prompt attention modes: add a dequant mode next to k8v5's "mode 7"; dkq256 == our head_dim — the unpack (low-2 + sign plane) mirrors `kv_k8v5` fifth-bit unpack, precedent exists |
| `fattn-vec-instance-*` combos (q8_0-turbo3, turbo3-q8_0, ...) | asymmetric K/V types | maps to Basalt's Kfmt/Vfmt split already present in `KvFormat kKvHybrid` |
| `examples/turboanchorkv` | anchor-KV demo | reference for needle testing, T2 |

`KvFormat` enum gains `kKvTurbo3` (+ `kKvTurboK3V4` hybrid); `KvHostPools` gains `k_tq/v_tq` rows
(slab layout per 4-cell page = 16 B/cell extra vs q4 — the page-table machinery does not care).

## 3. Phases

- T0 (DONE, this host): ported core + parity study + this note.
- T1 (4080, DONE 2026-12-14, see 1b): real K/V rows captured and studied; group size decided -
  128 fork-exact (per-64 is +/-2% relMSE for +4% bytes).
- T2 (~2-3 days): `kv_turbo.cu`: quantize-at-append kernel + QSA attention dequant mode +
  parity tests (`kv_turbo_parity.cu` like `kv_q4_parity.cpp`); needle/bench delta vs `--kv q4_0`
  and `--kv int8` at 32K/128K on one artifact; acceptance: RULER-ish needle within -2 pts of
  q4_0 at 3.125 b/v, throughput within 5%.
- T3 (~1 day): `--kv turbo3` CLI + serve wiring, host-pool tier (kv_stream), bytes/cell telemetry
  on the `kv` line; docs (configuration/gpus + changelog entry).
- T4 (optional): turbo2 host-tier for parked conversations + `conversation_cache`; InnerQ
  equalization if real keys show channel spread > 1.2 ratio (the study's dist-C says the gain
  is large when they do).

## 4. Relationship to the other two ports

- **Reposition (P0 done)**: independent and complementary. Turbo formats are position-free
  *within a group* (the norm/rotation never touches RoPE angles) — a pre-RoPE captured key
  quantizes through the same path; the corrected-norm and the rotate-once placement commute.
  One host tier (pre-RoPE, turbo3) = -2.6x bytes AND unbounded frames. Keep in the same project,
  separate PRs.
- **SGF (2612.17084)**: still closed/patent-pending; irrelevant here beyond confirming the trend.
- **Dense models**: on non-QSA artifacts the fork's types apply with zero model changes (that's
  llama.cpp's `--cache-type-k turbo3` equivalent) — if Basalt's dense paths share the pool code,
  this is the same kernel work, no policy work.

## 5. Risks

- Group-128 norms are coarser than per-32 (finding 3): if real keys have local spikes, prefer
  per-64 groups with a recalibrated N(0,1/64) codebook — cheap to test in T1, changes only the
  table + byte layout constant.
- V-side quality: their HIP data says V needs more bits than K; Basalt's k8v5 already found 5-bit
  V comfortable. Recommended default to evaluate in T2: **K turbo3 + V q4_0** (488 B/cell) and
  **K turbo3 + V turbo4** (464 B/cell) against **K+V turbo3** (400) and today's q4 (576).
- The fork stores the sign plane separately (3+1 split) — vectorised dequant wants
  byte-aligned 3-bit packs; the k8v5 kernels already solve the identical problem for q5.

## 6. Attribution

Port: TheTom/llama-cpp-turboquant (MIT) — keep NOTICE lines; algorithm: arXiv 2504.19874
(TurboQuant, Zandieh et al.). Basalt's WHT precedent: `kv_q4.hpp` / `kv_k8v5.hpp` (fwht256).
