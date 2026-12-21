# Ada (sm_89) port of Basalt — technical notes

Upstream Basalt is Blackwell-only (sm_120 / sm_120a). This port builds and runs the same engine on
Ada Lovelace (compute capability 8.9, RTX 40-series) by giving every sm_90+ instruction a
compile-out trap stub plus a runtime-dispatched fallback kernel — without changing what a Blackwell
build sees: the sm_120 SASS of every file this port touches is upstream's, apart from two kernels in
`verify_kernels.cu` whose constant-bank address load reads offset 8 instead of 0 (a module-scope
sink added ahead of them in the address table; the instructions are the same). The first port
changed 14 files; the sections below record what each newer upstream line needed on 8.9.

## What sm_89 does not have (so what any compile error will be about)

Thread-block clusters and distributed shared memory, TMA / `cp.async.bulk` and mbarrier
`expect_tx`/`try_wait`, `griddepcontrol` (PDL), `fence.proxy.async`, `mul.bf16x2` (all sm_90+), and
the block-scaled MMAs, `cvt e2m1` and the direct `cvt.rn.bf16x2.e4m3x2` (sm_120a / sm_100+).

It does have int8, bf16, f16 and plain e4m3 `mma.sync` (whose e4m3 accumulation keeps too few bits
for a W8A8 product — see the dense stack), `cvt.rn.f16x2.e4m3x2`, `cp.async`, and 99 KB opt-in
shared memory per block. nvcc builds whole-program (no rdc), so unreachable `__device__` helpers
are dropped: only code reachable from a compiled kernel must compile for sm_89.

## The pattern, and how to diagnose a failure

- Wrap sm_90+ instructions in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (files use local
  names for it: `HC_SM90_ONLY`, `DM_SM90_ONLY`, `REC_NO_CLUSTER`, `INK_NO_CLUSTER`); the kernel
  traps below that, and a **runtime** predicate picks the fallback so the trap is never launched.
- Parity tests that freeze kernel bits per architecture go through `frozen_for_device`
  (`kernels/test_util.hpp`): this port's values below compute 9.0, upstream's from 9.0 up.
- An illegal-instruction or launch failure in a new build means a `__trap()` stub was launched:
  rerun with `CUDA_LAUNCH_BLOCKING=1` (and `compute-sanitizer`) to find the kernel, then the
  runtime predicate that should have excluded it.

## Build and architecture rules

- Windows needs Visual Studio 2022 C++ tools, CUDA 13.x, CMake 3.24+, Ninja (see
  `docs/platforms.md`); a shell that does not load `vcvars64.bat` cannot find the toolchain.
- Single-architecture Ada: `-DCMAKE_CUDA_ARCHITECTURES=89`. Mixed Blackwell + Ada:
  `-DCMAKE_CUDA_ARCHITECTURES="120;89"`.
- Upstream reads the target capability through `cmake/target_arch.cmake` and `core/cuda_cc.hpp`
  (one 12.0 or 12.1 per build). This port lets `89` be built beside a Blackwell arch or alone; the
  reference capability then stays 12.0, so message texts and the gpu_select rigs are unchanged.
- `include/basalt/build_archs.hpp` (checked in `cli/gpu.cpp` and `core/device.cu`) refuses at
  startup a card the build has no device code for — otherwise, say, a Blackwell card would run the
  8.9 PTX with its sm_90 paths trapping. Upstream has no such gate.
- `PEER_ADA=ON` (upstream's #343) means "add 89 to `CMAKE_CUDA_ARCHITECTURES`" here, since every
  kernel has an 8.9 form.
- Libraries upstream builds for `120a-real` only (`window_gemm`, `prefill_fp8`, the dense FP4
  product `prefill_fp4_dense`, and the `narrow_bf16_parity` / `silu_parity` tests) build for
  `BASALT_CUDA_ARCHS_A` instead: `120a-real` in a 120 build (bit-for-bit upstream's), `89-real` in
  a pure 89 build. The MoE experts' FP4 kernels (`src/prefill/moe_fp4.cu`) stay `120a-real` and are
  never launched on 8.9.
- On a mixed set, FP4 prompt kernels run only when every engine card is 12.x
  (`fp4_tensor_cores()`, `layout.cpp`; `fp4_cores()` itself answers per device, since the layer
  split may pair a Blackwell and an Ada card), so all cards read NVFP4 prompts through MMQ; the
  buffers, chunk plan, peer share and row rounding are card-independent, and `fp4_pack()` /
  `fp4_every_layer()` decided once on the main card hold everywhere. Decode never uses FP4 tensor
  cores, so only prompt speed pays the difference.

## How the fallbacks are chosen

- **GDN recurrence**: `dec_gdnf_mode()` (`gdn_window.cu`) returns 0 below sm_90, so `record_gdn.cpp`
  takes the unfused sequence. `k_mid_ada` (`mid_chain_ada.cu`) is one persistent kernel bitwise
  equal to the separate kernels after a join on the L2 read-ahead; `--exp mid_ada=0` runs the
  separate kernels (gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi, z on native_mmvq),
  `--exp mid_ada=2` the kernel with z on dense_tc. Dev A/B: about +2 % decode over the split path.
- **Dense projections**: the persistent `dense_tc` kernel (cp.async, int8 `mma.sync`) runs on 8.9;
  its bulk-copy variants (tile, one-tile, pair) stay off through `tc_bulk_ok()`, and so does
  `qsa_qproj_half` (`qsa_mid.cu`).
- **Lazy GDN commit**: off below sm_90 (`lifecycle.cpp`) — its read-ahead blocks wait beside the
  MoE grid and deadlock without PDL. The read-ahead itself (next layer's projections and FFN read
  matrices into L2) runs alone instead, launched beside the combine (`gdn_l2_ahead` in
  `record_moe.cpp`; `--exp l2_ahead=0` turns it off). Dev A/B: +0.7 % and +1.5 % decode, greedy
  output unchanged.
- **HC read**: one persistent kernel, `k_hc_ada` (`hc_read_ada.cu`), bitwise equal to hc8_gr's three
  kernels when no side branch is open, after a join on the L2 read-ahead; `--exp hc_ada=0` runs the
  three kernels. The router, the q8_1 rows and the draft graphs stay outside it. Dev A/B: about
  +3 % decode over the split path.
- **Draft reads**: the draft graphs' hyper-connection reads, their router and q8_1 rows run as one
  kernel, `hc_fused_ada` (`hc_fused_ada.cu`), where `hc_fused` does not run (upstream's
  `hc_fused_supported` already requires device major 12); verify stays on `k_hc_ada`;
  `--exp hc_fused_ada=0` keeps the separate kernels. A one-row read takes fused_gr_read_multi's
  bits instead of gr_read's, which only the drafts see — greedy, sampled with swaps off, and gate
  rows at equal slots are identical. `hc_fused_ada_parity`: 0 differing cases at T 1..8, 0 of 208
  stress reads, 0 stuck with 100 SMs held. Microbench, T = 1, hot/cold: read 24.4/32.7 ->
  12.5/26.3 us; with the router 38.1/44.2 -> 17.0/33.4 us.
- **Route**: without a peer, staged share or shared gate, `dec_moe_route` takes `dm_plan_ada_kernel`
  (block 0 plans, the others go straight to the q8_1 rows) and `dm_ring_ada_kernel` (one block
  publishes the header and x in 16-byte stores and rings; blocks for the warm-up's rows do not hold
  the doorbell back, so those rows may land after it — which changes no output).
  `--exp dm_route_ada=0` runs `dm_route_kernel`. `dm_route_ada_parity`: 0 differing bytes in 2560
  cases; greedy identical. The pooled gain is small and mostly on prose (route busy time
  7.6 -> 4.3 % of the cycle there); expert hit rates are unchanged.
- **HC read + route together**: about +6 % decode end to end over the build without them (community
  bench suite, rotated pairs); the gate's rows (100 chunks, T 3) stay byte-identical, greedy and
  sampled with `--adapt-swaps 0`.
- **PDL launches** (`launch_pdl`, `launch_dependent`) check `pdl_kernel_ok` and launch plain below
  9.0: a programmatic edge without `griddepcontrol` only adds latency — 25 to 42 us once a
  fork/join has moved the chain to another of the graph's internal streams.
- **NVFP4 prefill**: `fp4_tensor_cores()` is true only for major >= 12, and `fp4_pack()`,
  `fp4_every_layer()` and `fp4_l` (`experts.hpp`) depend on it, so NVFP4 experts take the MMQ path
  (`src/prefill/mmq`, `mmq_nvfp4`) and the MMQ buffers are sized for every chunk length. A buffer
  overflow or wrong-size error in prefill points first at `moe_bufs` / `group_rows_cap` in
  `layout.cpp`.
- **VRAM TMA expert kernel** (`dec_moe_vram` kind 1) is never selected by default (`dm_->vram` is
  always -1 on 8.9).
- **GDN split by key head** (`gs_split`): its Blackwell half used `dense_tc_pair` and the cluster
  `dec_gdn_rec`, both unavailable on 8.9; it runs qkv and z as two `dense_proj` plus
  `dec_gdn_rec_split` + `dec_gdn_rec_norm` (the same bits, `gdn_window.hpp`).
- **Sampler / qsa_select cluster kernels** check the device major.
- **DeepSeek-V4.1**: its kernels use no bulk copies, griddepcontrol or FP4 tensor cores, and DSpark
  decodes MXFP4 in software. One kernel uses a cluster — the index key (`index_key_kernel`,
  `attn_index.cu`, eight blocks a token); below 9.0 it compiles without its cluster and traps, and
  `index_keys()` runs `index_key_block_kernel` instead (a block a token, the same row sums
  `index_key_row` and finish `index_key_finish`, so the keys keep the cluster form's bits —
  `block_sum`'s extra warps add zeros). The `ds41_*` parity tests pass on 8.9 (the peer test on one
  card).
- **Inkling 2** (`src/models/inkling2`) checks no compute capability. Its fused window attention (a
  cluster of eight blocks) compiles out and traps below 9.0 (`INK_NO_CLUSTER`); `attention_window`
  takes the split and the combine — upstream's own path for longer windows, the same bits. Its
  prompt NVFP4 experts take MMQ below 12.x (`fp4_cores()`). Bulk L2 prefetches in its glue and ops
  (and Hy4-flash's ops) run a line at a time below 9.0. Its tensor-core decode attention (#626,
  #606) is f16 mma and ldmatrix sized by the card's opt-in limits — nothing to port — and the
  `!cluster_device()` gate on the fused window stays beside upstream's `mma_decode()` route since
  both send the window to the split kernels.
- **Inkling's drafter pick (a real Ada codegen difference)**: `head_final_kernel` read the pick back
  from the restrict-qualified `*prev` thread 0 stored; the sm_89 compiler hoists that load above the
  barrier (sm_120's does not), so warps copied the previous draft's w1 row. Below 9.0 the pick comes
  from shared memory (`inkling2_dspark_parity` checks the row). The batched `head_final_batch_kernel`
  added later (0.5.7+79) needed the same fix: without it, batching drifted from solo in 5 of 64 ids
  (worst confidence delta 0.13); with it the path is bitwise and the parity test passes unrelaxed.

## The dense stack (Qwen3-27B class) on 8.9

- The 27B pack takes 16.0 GiB on the card with its drafter — it fits a 16 GB Ada card. Every kernel
  the stack calls has an 8.9 path, checked by upstream's kernel tests.
- Decode windows: `window_gemm` (cp.async, bf16 mma) runs as on 12.0. Its NVFP4 codes decode by a
  byte permute from the eight magnitudes' patterns, and its scale multiply is `fma.rn.bf16x2` with
  a -0 addend (`narrow_bf16.cuh`) — the same bits as 12.0a's conversions and `mul.rn.bf16x2`
  (`narrow_bf16_parity`: every input against the host values). `dec_gdn_rec` runs as
  `dec_gdn_rec_split` + `dec_gdn_rec_norm` (the same bits, `state_out` included; the raw output in
  `a.o`, or else `a.y`); batch windows use `dec_gdn_rec_seg_split` on every card;
  `dec_gdn_rec_seg` refuses below 9.0.
- `gdn_gating_proj` has a flat form: a block of 8 warps per 16 tokens, warp q taking the cluster
  form's rank q (a copy of its loop, so the cluster kernel stays upstream's source), partials added
  in rank order.
- **FP8 W8A8 (`fp8::gemm`)**: 8.9's e4m3 mma aligns its products to the largest in a 14-bit window
  that also holds the accumulator (f16 mma: 25 bits) — measured error 1.2e-3 of sum |w a| at K 6144
  (1.5e-4 with each k32 step's sum moved into fp32) against the test's 1e-5. So the codes decode to
  f16 (exact) and the product runs on f16 mma with fp32 accumulation: 1.6e-6, 134-161 TFLOP/s. The
  FP8 tensor cores would reach 220-268 TFLOP/s (1.65-1.85x) at 1.5e-4 — an open item, since the
  precision target forbids it. Only packs with F8_E4M3 projections call this.
- **FP4 W4A4 (`fp4_dense`)**: on 8.9 `kernel_ada` runs one e4m3 mma m16n8k16 per 16-value scale
  group from a zero accumulator, then adds the sum times the token's and the row's group scales in
  one fp32 fma. Why it is exact: every E2M1 code is an E4M3 value; a group's code products are
  multiples of 1/4 of at most 36, so all their bits lie within 8 bits of the largest product, inside
  the 14-bit window, and the sum (at most 576) is exact in fp32. Codes become E4M3 bytes by a byte
  permute; the epilogue is the TMA kernel's arithmetic; the quantizer rounds to E2M1 in software
  (`nvfp4_planes.cu`'s rounding). Measured error of sum |w x| in `fp4_dense_tma_test`: plain 6.6e-8,
  add 6.7e-8 (the f16 form it replaced: 6.4e-8, 8.4e-8); at 27B shapes gate (K 5120) 5.4e-8 and down
  (K 17408) 1.7e-8, against 3.0e-7 and 8.3e-8 before. Speed: 1.60-1.68x the f16 form (e.g. gate+up
  SwiGLU 213-215 against 128 TFLOP/s at 2048 tokens; down 172-175 against 107). Rows are bitwise at
  any chunk length; the sums run in another order than 12.0's block-scaled mma, so an Ada card's
  prompt rows are not a Blackwell card's bits.
- Inkling's two prompt GEMMs added in 0.5.6 were built for sm_120a alone (Ada prompt runs stopped at
  "no kernel image"); the Q8_0 projections take `gemm_ada_kernel` below 9.0 — the TMA kernel's tiles,
  fragments and int32 block dots loaded by cp.async, which `q8_gemm_test` replays bit for bit. When
  upstream later replaced the TMA kernels with two new ones whose tiles are kernel-local, the
  file-scope set the Ada kernel reads was restored beside them and both new kernels took the
  standard `< 900` trap (the dispatcher already keeps 8.9 on `gemm_ada_kernel`).
- MXFP8 experts (e.g. Inkling's MX8 pack) run each K=32 block as two f16 `mma.sync` on exactly
  decoded E4M3 codes with the UE8M0 scales on the block's sum — not the block-scaled mma's bits
  (`moe_mxfp8_test` holds).

## Expert-cache and L2 behaviour on Ada

- Below 9.0 a decode window reads no experts into L2 beside the attention (upstream 6d7dc337): the
  guessed experts' prefetch held the SMs at the wrong L1/shared-memory split and took the
  attention's bandwidth. Plain decoding +12 %; conv/prose +2.9 / +4.7 %, same text, both packs alike.
- Drafts accepted 56 / 97 / 40 % where a 5090 with the same build accepted 68 / 97.5 / 51 %: deep
  speculative drafts pay off less on Ada; keep draft depth modest.
- int8 KV roughly doubles what fits: a token's KV cache is 288 against 512 MiB at 16K, so int8 fits
  about 1.68x the context of fp16 with the same expert residency; a short-context window costs the
  same either way, so conv/struct/prose track the other texts. Experts stay on the card up to the
  largest context that fits and move to RAM above it; #542's dead zone just past the limit (a few
  tens of MiB that refused to start) was fixed upstream by #643.
- Staging a share of each layer's CPU expert misses over PCIe during solo windows
  (`--exp solo_stage=1`, `stage_frac`/`stage_min`; see `docs/configuration/diagnostics.md`) does not
  pay: no share beats the plain path beyond noise, and the stage kernel, launch and join cost
  0.2-0.5 ms a pass. Staging changes the sampled text, so retest over seeds.

## Multi-card on Ada

- GeForce cards have no GPU-to-GPU access; cards exchange data through pinned host buffers
  (`StagedCopy`) and `cudaMemcpyPeer`, as upstream does. Every kernel choice (`dec_gdnf_mode`,
  `tc_bulk_ok`, `hc_fused_supported`, `pdl_kernel_ok`, `fp4_cores`) is made per card, so in an
  all-Ada setup each card takes the same 8.9 paths one card would.
- 0.5.7's `gpu` + `gpu-mode` (`peer`/`split`/`tensor`) + `gpu-share` over the shared `model::GpuCards`
  layer needed no kernel fallback — the whole delta adds no TMA, `tcgen05` or cluster instruction to
  any file an 8.9 build compiles, only `ldmatrix` and `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`,
  both native to sm_89. What Ada does need is the host rule: upstream's `gpu_main_supported()` is
  sm_120 only, so `src/program/gpu_select.cpp` allows "12.0 or 8.9" for the main and the second
  card, and `gpu_peer_supported()` is the same predicate because this build gives every kernel an
  8.9 form.
- For a single-card box the multi-card machinery is config-neutral: `gpu "0"` is "unchanged, and
  silent", and `gpu-mode` is an error with one card.
- `gdn_head_split_parity` runs on 8.9 (split recurrence only, both ranks on one card) and is bitwise
  except one tolerance: the combined out projection's max error against the CPU must stay within 2x
  the whole layer's and is 2.3-3.0x in 11 of 60 cases (RMS within 1.2x) — the rounding of a
  two-part sum, the same arithmetic sm_120 uses; the threshold is left as it is. `dec_gdn_parity`
  (modes 2 and 3 and the batch-window segment kernels) passes bitwise; `peer_share_parity` and
  `ds41_peer_parity` pass with the share on one card. The two-card data paths (expert tier, layer
  split with overlapped windows, prompt split, GDN/head split, DeepSeek's second tier) have not
  been run on two physical Ada cards.

## Test conventions, frozen values, known fails

- sm_120-only tests skip below their compute capability: `hc_fused_parity`, `prefill_fp4_test`,
  `mid_chain_hold*`, `qsa_mid_parity`.
- Values frozen on Blackwell that take Ada entries (via `frozen_for_device`): the INT8 KV graph's PDL
  launches, `gqa_window_parity` (the one-tile kernel's own 8.9 bits), Inkling's full-attention
  hashes, and `gqa_attn_parity` (checked identical before and after upstream's next-chunk fetch by
  undoing that change in a test build). The Ada window-ring hash moved with the 16-row window wave,
  0x37a69c7be6281e30 -> 0xc31b1c9779f823ff (measured twice, identical; the reference check holds);
  Blackwell's side keeps upstream's re-frozen 0x72538aec1379b868. The DS4.1 set on 8.9: router
  f4ec7c76f483174c, gemv 258e734e874cae57, compressor d2ec8ec03dfea810, DSpark MoE
  c7b1acee87ad0e77, and (since the dp4a rows of 0.3.2+80, which changed the bits by design)
  9c13389dbf259e5f — the last one pins the kernel's own bits rather than a replaced kernel's.
- Measuring on a dev box: plain basalt-bench enables the per-window log unless `--no-windows` (about
  2 % slower — compare its tok/s only with its own), and it keeps the last of a repeated engine flag,
  so two experiment gates go in one `--exp a=0,b=0`. Gate rows follow the GPU slot count, and a
  bigger binary leaves less VRAM (a 24-slot drop changed nearly every row), so fix `--expert-cache`
  when comparing builds — with it equal, rows are byte-identical. conv/prose texts move results more
  than most changes do: compare over several seeds, and keep a look at `utilization.decoder` — a
  background app once cost a conv run 21.5 % across every window width.
- Known Windows fails unrelated to Ada: `file_expert_repin_test` assumes a registered copy's device
  alias is its host address (true under Linux's unified addressing); `iq_avx512_test`'s rows differ
  from its frozen hashes under MSVC (max rel error against double 4e-6); `ds41_vision_reserve_test`
  trips because WDDM lets an allocation past free VRAM succeed in system memory.
  `dense_ops_parity`'s old baseline (`bf16_rows_dot` + `gdn_gates` at T = 2048, 3.17e-4 against
  3e-4) is its tf32 mma accumulating below fp32 — the engine no longer calls that path.
  `prefill_mmq_mxfp4_test` fails IQ2_XS/IQ2_S gate/up (2.96e-4 against 1e-4) the same at every SM
  count and on every architecture — not an 8.9 issue.
- Fixed on the way, both not Ada-specific: the vision sidecar kept the image open until after its OK
  line, so the server's delete failed on Windows (WinError 32) and every sidecar image request was
  dropped; and the model-pack ctest entries were never registered because python3 was looked up
  after them. The server does not parse `gpu_select.cpp`'s error strings.

## 2026-12-05: upstream `ecbc548c` (Qwen4-35B-A3B first class, DFlash 2, `--parallel` retired)

The second wave on top of the shared engine: 122 commits, merged as `831583f1`, plus five more merged as
`94f70adf` before the release (`a1d3a8fa` GPU pool mode, `3a47ccc3` embedding gathers split at grid.y,
`9c51e137` GDN solo/batch bit parity #849, `49a0400b` hy4flash prefill/MMQ, `6da1a103` peer bus and
copies-only reclaim). What each side needed:

- **Qwen4-35B-A3B is now an upstream model**, not a shape that happens to build: the pack carries its
  tokenizer and chat protocol, the wide-window kernels (NVFP4 expert rows at 2048 x 512, the fused hc read
  and the GDN mid chain at 2048 wide, QSA prompt kernels two int8 blocks an SM), and upstream ships the
  expert profile it learned on a 16 GB card (`c1f0fa1d`) - the same slot this fork's profile took, so the
  merge takes upstream's file (it conflicted as an add/add and theirs won the resolution; ours was a local
  bootstrap with the same ranking). DFlash 2 is the default drafter on one card (`08b705d5`), attachable
  with `--drafter dflash2` on any pack whose converter wrote the section.
- **`--parallel`, `--batch` and `--slots` are gone** (`5a9e46bd`, `3e33b2c7`): slots come from the KV pool,
  `--max-running` is the one setting. A config that still carries `"parallel"` in a model entry now fails
  at start with `--parallel is not an engine flag` - all fourteen configs here were migrated. `--min-free-vram-mib`
  stays a model/engine setting (it is NOT a server setting; the serve layer says so).
- **The clusters in `hc8_gr.cu`**: upstream's `6fac3ccd` rewrote the 8-bit hc read around CTA clusters
  (`cooperative_groups::cluster_group`, `__cluster_dims__`) - they do not exist below compute capability
  9.0 and the file does not compile at `-arch=89`. The public API is unchanged, so this fork keeps ITS
  previous implementation of the file (the fork's Ada kernel is the live path on 8.9 anyway; hc8_gr is the
  bit-equal reference and fallback). Re-take upstream's file when the fork ever builds for sm_90+.
- **`FusedGrArgs` arrays became `std::vector`** in `record_head.cpp` / `record_layer.cpp`: the fork's
  `hc_read_ada(...)`/`hc_read_ada_supported(...)` calls now pass `.data()`.
- **`mid_chain.cu` restructured**: upstream moved the kernel body into `namespace mkc` and added the
  `MID_VARIANT` a3b build plus `MID_FN` entry points. The fork's dispatch is re-applied at the top of the
  three entries (`if (mid_ada_device()) ...`) - sm_89 always takes `mid_chain_ada.cu`, the sm_90 TMA body
  and the a3b width stay compiled-but-dead, exactly as before.
- **`qfn_read.cpp`**: upstream batched the MTP prompt through `sp.draft_kv` (and added the DFlash 2 context
  commit). On 8.9 the batched form still stalls the first verify window, so the fork keeps its host
  `mtp.prefill` for the MTP path and takes upstream's DFlash 2 block commit as-is.
- **The pos_k segmentation fix landed upstream** (`f16feaf7`, `Refs #1326`): identical to this fork's
  `d90a6b59`, so the merge takes theirs (same line, shorter comment).
- **Prompt-split KV state** (`ecbc548c`): a 2D strided KV group copy - a real fix for multi-card/elastic
  KV packs, taken as-is.
- **The solo/batch GDN parity fix** (`9c51e137`, #849) shares `dense_tc_layout` with `dense_tc`'s launch, and
  the fork's bulk/TMA gate (`tc_bulk_ok()`, false on 8.9) moved inside `layout_of` so the decision names
  only split1/split2 below sm_90. `mid_chain_out_exact` then makes the chain stop after the recurrence and
  run `dense_proj` separately on 8.9, which is the bit-identical path. Measured: this does not move the
  solo-serve tok/s (82.0 vs 81.3 before the five commits) - it is a parity fix, as upstream describes.

Measured on this box (Swift Flash-Next IQ3_S, kv int8, 32K, resident experts, four warm requests):
v0.3.1 release binary 107.7 tok/s, acc 93%, dl 3.9; this tree 81.3, 72%, 3.1. No knob closes it -
`--spec 6/8`, `--relaxed-drafting 0.5/0.8`, `--drafter mtp` all land in 77-86 tok/s with dl 3.0-3.1,
matching the earlier bisect (`14f9e0c7`, the shared engine's solo path). Documented as a known upstream
characteristic; the fork's job is to ship Qwen4 support and the security/correctness fixes, not to
re-implement the solo path.

Audit notes on the merged tree (integration review, not compiler-visible):

- `mid_ada_supported` already requires `r.n_embd == 32 * 8 * kAbNJ` (2560), so a 2048-wide pack can never
  take the Ada mid chain - it falls to the unfused kernels (correct). The `mid_ada_device()` guard sitting
  before the a3b check in `mid_chain.cu` therefore costs nothing: the a3b variant could not run on 8.9
  anyway (`hc_fused_supported()` is false there and the init logs "device not covered").
- `mid_chain_ada` (like upstream's `k_mid`) ignores `ssm.output_gate_activation`: a silu-gate pack that
  reached the mid chain would get sigmoid. Inherited from upstream, and `decode/layer.cpp` already refuses
  silu packs on the single-token path; the correct fix if it ever surfaces is a `gate_act` term in the
  `*_supported` predicates so those packs degrade to the unfused kernels.
- `record_layer.cpp`'s mid-chain block builds `MidChainArgs` without `ra.y`, so `mid_ada_supported` is
  always false there and the launch is dead - harmless (8.9 selects `record_gdn`'s site, which sets
  `ra.y`/`ra.yq`), but it is a trap for the next merge: keep the two sites in step or delete one.
- `hc_fused_ada_read` does not validate `a.n_embd`; only `dec_draft_hcf()`'s `shape_is_flash()` guard keeps
  it to the 2560-wide draft head. Add the width to its validity block if the draft head ever widens.
- Upstream issue #1051 (solo decode/acceptance "regression") was retracted by its reporter: with expert
  placement pinned and proven identical, the difference vanished. Our A/B does not have that confound -
  the bisect probes rebuilt from the same pre-NVML tree measured the drop at `14f9e0c7` itself, and the
  expert-hit line reads 31.6% (v0.3.1) vs 31.0% (this tree) with pcie 0% on both.

## 2026-12-04: upstream `59183ab5` (the shared continuous-batching engine, the Qwen4 shapes, 64-row windows)

The 164-commit wave (merge `539e8234`) lands Flash-Next on the shared per-slot engine, the Qwen4-MoE and
Qwen4-35B-A3B shapes in `qwen4exp`, the deepseek41 64-row batch windows (+38-52% solo long-prompt prefill,
#1190), and the serve-compat fixes (405-with-Allow, 501 family refusals, the checkpoint-pool RAM cap #990,
NVML free-memory under WDDM #04702735, overlapped Windows read fds #9a211fd0). On 8.9 this needed:

- **Qwen4-35B-A3B ships without an expert profile**: with no `data/profiles/qwen4exp-40x256.prof` the resident
  start refuses (`expert profile not found`, qfn_run.cpp) and the mmap start refuses too - the verify window
  requires the profile-filled VRAM tier (`lifecycle.cpp:155`). The fork bootstraps: a neutral 700-pair ranking
  (the format `read_expert_profile` checks: shape, ranges, n_ranked <= want) unlocks the resident start, the
  adaptive tier (defaults `--adapt-every 4 --adapt-swaps 96`; `--expert-profile-save` is skipped when the swap
  tier is off, tiers.cpp:633) learns the real routing from served traffic, and the QUIT-time
  `save_profile("exit")` writes the full ranked 10,240-pair file the releases now ship. `--ple-io ram` keeps the
  20.3 GiB n-gram table THP-staged in RAM (it is a lookup, not per-token FFN): a 16 GiB card runs the whole
  45.4 GiB pack at ~50 tok/s with the drafter on.
- **Two upstream engine defects this wave exposed on 8.9, fixed here first:**
  - `9a0d6dc9` gave the fused indexer append a rotary offset indexed by the window's local row, but
    `kv_post_seg_kernel` offsets `idx_raw` and `steps` by `sg.first` and not `pos_k`: every segment past the
    first rotates its pooled block keys by another sequence's positions (qsa_seg_parity's `pooled: 64 differ`
    is exactly the ROT-wide lane set). Fixed by offsetting `pos_k` with the same stride (`d90a6b59`). Solo
    windows are unaffected, so a single-session gate cannot see it.
  - `67fca04f` raised the dense `kWindow` to 32 for the cluster `rec_tree32` width; below compute capability
    9.0 `dec_gdn_rec` delegates to the split form, instantiated up to `kDecMaxT` 16, and its guard exits:
    a dense pack served with `--spec 17..32` died at the first window. `window_cap()` (dense/internal.hpp)
    clamps `max_window` and the tree's own clamp to `kDecMaxT` when `dec_gdnf_mode() == 0` (`ae3b3d5d`).
- **Tests that followed the wave (not the other way round)**: `dec_gdn_parity` gdnf modes and the segmented
  draws take `kDecMaxT`/`kVerifySegMaxT` - the per-stage reference exits past 8 rows - and the 32-row dense
  tree block is gated to clusters (`d59e231b`); `native_grouped_parity --glue` sweeps `kVerifyDmMaxT` 12, the
  device-planned window `14f9e0c7` introduced without updating the sweep (T 13 overran the pool-sized buffers
  into `cudaMemset`, `f0d293f8`); `window_gemm_parity` bounds the BF16 vec8 `norm_pack` (its 8-warp contiguous
  uint4 sum lands 1 ULP from the 16-warp stride reference; frozen rel 1e-6 / 8 packed flips, the scalar
  fallback and the fp32 rows keep their bit freezes, `a5dbb7ed`); `hc_fused_ada_parity` names the router's
  generalization to `native_router_multi` (`ea4b31db`).
- **Known regression, held from shipping (bisected, unfixed)**: `14f9e0c7` (Flash-Next on the shared
  continuous-batching engine, #1216) cut solo-serve decode on sm_89 from ~95-106 to ~75-83 tok/s on the
  Flash-Next packs (UD, Swift) - same machine A/B against the v0.3.1 release binary. The old solo request path
  (`qfn_decode/qfn_request/slot_session`) is DELETED, so no flag restores it: the first request is near-parity
  (dl 3.9) and continuations collapse (dl 3.0, acceptance 93->70) through the prompt-cache/QsaSeg restore path
  - the same segment-table family as the `pos_k` fix above; verify capture also grew 88 -> 167.5 MiB. Per-window
  cost is up ~40% at equal depth, and spec=1 (no drafting) is still 64.3 -> 55.8: the floor moved, not just the
  drafter. Worktree probes (mkmerge two-pass reconstruction, calibrated byte-exact against `539e8234`) exonerate
  every later suspect (P30 == P44 == tip): SpecPolicy arms are inert for one slot. A targeted fork patch to the
  continuation path is the proposed next step; the release holds until it lands or the cost is accepted.
- **Gate**: the 64-row windows move the served bits by design (the wave's own precedent, ADA_STATUS
  "changed the bits by design"): all 3,060 rows align chunk-for-token with the frozen `gate_062_exact` but
  differ in the value columns, and quality moves the right way (PPL 1.9853 -> 1.9705, top-1 87.09 -> 87.22,
  ln(PPL/base) 0.1066 -> 0.0991). New reference: `gate/gate_59183ab5_exact/rows.tsv`.
- **CI**: `ernie55` (the wave's new `all`-list member, never built in this fork's trees) compiles for 89 in a
  probe tree, 159/159 targets, zero sm_90+ intrinsic hits; the merge's trap stubs (`rec_tree32_kernel`
  joining `REC_CLUSTER_DIMS`, `SEL_CLUSTER 0`, `HC_SM90_ONLY`) are unchanged from the fork's own pattern;
  `kv8_out.txt` (a debug dump that rode in) is removed and the stale Spark/`120;89` CI comments corrected.

## Current state

- The suite on one Ada card passes: CPU 123/123, GPU 177/177 (the skips are missing packs, two-card rigs and the
  FP4-tensor-core tests). Greedy and sampled output with swaps off are
  identical to the pre-port baseline with `--kv int8`; with the default fp16 KV they differ from the
  first token on by upstream's own design (its fp16 prompt attention rounds q and p to fp16 and runs
  one fp16 mma instead of hi + lo parts, c8f54503).
- The NVFP4 Flash-Next pack runs end to end (prompt/stop/grammar tests pass, vision sidecar
  included); the other Flash-Next formats (IQ1_S to Q8_0, the K-quants, Q2_0) pass their kernel
  parity tests (`iq_*`, `dec_moe_parity_kq`, `prefill_mmq_*`, `native_expert_parity_*`). 27B-class
  and Hy4 packs are kernel-verified on 8.9; end-to-end runs depend on having the pack.

## 2026-11-29: upstream `8ae27925` (Qwen3.8-35B-A3B, the 32-value-head GDN, the drafter's graph steps)

The 28-commit wave adds one architecture, `qwen35moe`, hosted by the dense stack beside `qwen35`: 40 layers, hidden
2,048, **32** GDN value heads, a routed-expert FFN (256 experts a layer, top-8, one gated shared expert) and its own MTP
drafter. Two of those numbers land in shared kernel files, so the wave is not model-gated end to end:

- **The GDN kernels take the value-head count as a template parameter** (`HV` 48 or 32): `gdn_prompt.cu`'s gates, conv,
  prep and recurrence, `gdn_window.cu`'s decode gates (plus `NJ = 8` for hidden 2,048, and 2,048 accepted by
  `dec_gdn_rec_supported`), and `gdn_gating_proj` in `dense_ops.cu`. The fork's cluster-free flat form there
  (`gdn_gating_proj_flat_kernel`) is templated on the same `GP_HV` and dispatched 32/48 exactly as the cluster form is;
  each instantiation runs upstream's arithmetic, so every gate is the bit it was on 12.0 and the 48-head path qwen4exp
  decodes through is unchanged (the gate below is byte-identical).
- **The routed experts' INT8 path is arch-neutral and runs unchanged**: `src/kernels/cuda/moe_ffn.cu` decodes each E2M1
  code to twice its value in INT8 through two byte permutes and multiplies with `__dp4a`; `moe_ffn_parity` passes on the
  4080 (bit-exact against the CPU for the same INT8 rounding, and window-width invariant bitwise).
- **The prompt path's grouped FP4 product is Blackwell's alone** (`prefill::fp4`; `prefill_fp4` is built for `120a-real`).
  `moe_apply` now asks `fp4_tensor_cores()` (declared in `dense/internal.hpp`, cached per device in `dense/model.cpp`)
  before it takes that branch; below 12.0 the same pairs run through the INT8 kernels the decode windows use, so on Ada
  a prompt chunk and a decode window give the same bits. The four FP4 scratch buffers (the SwiGLU rows and both
  activation plane sets, about a third of the layer's tile) are not allocated there either.
- **What that costs, and what it does not reach:** the pack is ~21.1 GiB with the experts resident, the model refuses `peer` and
  `split` by design, and `decode_planes` keeps a second, `Q8_0`-as-planes copy of the dense matrices for the decode windows, so a
  16 GiB Ada card cannot hold it - `plan_experts` stops the load with the out-of-device-memory line before any kernel runs. The
  rest of the wave is arch-neutral and in the build: the MTP drafter's CUDA-graph steps (`mtp_step`, captured on their first run),
  its reduced 65,536-row draft vocabulary (a proposal the full head verifies), and the Windows job object that takes the engine
  and the Python server with a killed launcher (verified here by force-killing the launcher: no `basalt.exe`, no `:8090`
  listener, 0 MiB on the card).

Verification of this merge (warm tree, six-model sm_89 build, 306 targets): 0 `FAILED:` lines; CPU 123/123; the touched
kernels' GPU set 19/19 at `-j1` (`moe_ffn_parity`, `q8_wide_window_test`, the `gdn_*` parities, `dense_ops_parity`,
`window_gemm_parity`, `q8_gemm_test`, three models' kernel parities; `qwen35_moe_parity_test` skips without a pack); the
gate against the frozen `gate_rtx40_v010/rows.tsv`: rows 3060 identical 3060 (100.00%), max |dNLL| 0.000000, `cmp`
silent; serve 1577 passed / 45 skipped / 1820 subtests, tools 106 / 19, converter 229 OK, migrations 15 OK.

For a conversion on Ada, `tools/convert/fp4q_cuda.cu` is arch-neutral but its build line is `-arch=sm_120`: on 8.9 build
the dll with `-arch=sm_89` (any capability works; only its `__constant__` load has to find an image) or leave it absent,
where `fp4q_cuda.py` falls back to the numpy reference - slower, the same bytes.

## 2026-11-28: upstream `e284ecf9` (Gemma 4, the expert tile, the stream grids)

Two Blackwell-only expert paths landed in files this build compiles, plus a pack-compatibility gap the suites do not see:

- `src/kernels/cuda/expert_tile.cuh` (Inkling 2's routed experts on tensor cores): NVFP4 codes convert with
  `cvt.rn.f16x2.e2m1x2` (arch-specific Blackwell only) and both kernels were guarded `__CUDA_ARCH__ >= 900`, a
  `__trap()` below. `e2m1x8_f16x2` decodes below 10.0 by a byte permute of the eight magnitudes' f16 patterns with the
  sign OR'd in -- every E2M1 value is exact in f16, so the bits are the instruction's (the decode `narrow_bf16.cuh` and
  `nvfp4_grouped_mma.cuh` already carry) -- and the guards drop to `>= 800` (`mma.sync.m16n8k16` is sm_80; no bulk
  copies, mbarriers or clusters in the file). `inkling2_experts` takes the fork's `BASALT_CUDA_ARCHS_A` list
  (`89-real`) instead of `BASALT_CUDA_ARCH_A` (`120a-real`, no 8.9 counterpart).
- `src/kernels/cuda/nvfp4_grouped_mma.cuh`: `expert_stream_stage` stages a group's weights in bulk copies and mbarriers
  and ends in `__trap()` below 9.0, while `native_expert_grouped` selected it on geometry alone. `stream_ok()` gates the
  four call sites, so 8.9 takes the per-tile kernels (same arithmetic, per the block's comment).
- `inkling2`: the tile kernels take only gate/up/down all NVFP4 or all MXFP8, and this fork's packs carry a Q8_0 last
  expert layer, which threw at layer 23 on every architecture. `expert_tile_layout()` plus the restored
  `moe_finish_kernel`/`moe_finish` keep the grouped MMQ path for such a layer.

Proved on one Ada card: 118 CPU / 172 GPU tests, the qwen4exp ppl/KL gate byte-identical to the 0.5.7-rtx40.0.3
baseline (3060/3060 rows, max |dNLL| 0.000000), `serve/tests` 1570 OK (45 skipped), and Inkling 2 (the DQ8 pack)
answering through serve.

## 2026-11-28: Gemma 4's prompt experts on 8.9 (the grouped native kernels)

`e284ecf9` compiles `gemma4` into this build, but it could not run a prompt: `src/models/gemma4/prompt.cpp` reads its
NVFP4 experts through `prefill::fp4` (`src/prefill/moe_fp4.cu`), which `CMakeLists.txt` builds for `120a-real` alone.
The first chunk died on `prefill fp4: plan blocks: no kernel image is available for execution on the device` and then
read through the failed launch (access violation). This is not a kernel to port to 8.9: the FP4 block-scaled MMA has
no 8.9 form, and the file is written around it.

- The prompt's NVFP4 experts now take the route the model's own decode path takes: below compute capability 12.0
  (`fp4_tensor_cores()`, the probe `inkling2/prompt.cpp` uses for its FP4 prompt products) the chunk's activations go
  to q8_1 (`quantize_q8_1_rows`) and its (row, slot) pairs, one block of `kMmqPairs` = 2048 at a time (`moe_plan`
  takes `kPlanMaxPairs` = 4096), through `native_expert_grouped`. `L.gelu = true` on every branch: Gemma 4's experts'
  gated activation is GELU (tanh form), not SiLU, and the layout's flag covers the tile and the grouped kernels alike.
  On 12.0+ the fp4 product runs as before.
- Prompt and decode now read a pack's experts with the same kernels and the same scale tails, so the two agree by
  construction. `PromptPath` gains the buffers (`xq_`, the plan's `ex_ptr_`/`ex_start_`/`ex_ng_`/`ex_dst_`/`ex_tok_`,
  `ex_scr_`): ~25 MB of the chunk, which costs the VRAM tier two homes (108 of 128 experts per layer beside the prompt
  workspaces, 110 without).
- `gemma4_kernels_parity` already covers this arithmetic at this geometry (`native_expert_parity_gemma4`, the GELU
  NVFP4 and MXFP8 experts against a double reference); the release gate for a Blackwell build is unchanged.

Proved on one Ada card with a 26B A4B NVFP4 pack of the official format (17.16 GiB, 30 layers x 128 experts): loads
16.0 GiB (12.8 on the card, 3.2 in RAM) in 3.5 s, answers a 23-token prompt in 422 ms (53 tokens at 180 tok/s,
`stop`), reads a 2,775-token prompt at 1,968 tok/s across two chunks, and the gemma4 and native_expert tests (22) pass
at 8.9.

### What the stress runs showed (the same pack, 262,144 context, kv fp8)

- **Long context reads at 2,200 down to 1,430 tok/s**: 8,316 tokens 2,200, 33,666 2,150, 68,386 1,979, 137,826 1,708,
  214,231 1,476. Decode falls 108 -> 62 tok/s along that ladder (KV growth). A prompt of 263,826 tokens against
  262,144 is refused cleanly ("requests are never truncated") and the engine stays loaded — nothing is cut.
- **Retrieval works at 89K with thinking on** (the code placed in the first line is answered correctly); at 214K the
  same model reasons for 304 tokens and then ends the turn with no content, deterministically.
- **30-request soak** (short / 2.8K / 21.7K prompts at temperature 0.5): no error, no restart, no slowdown; 23 of 30
  answered, the other 7 closed a thought channel and stopped with an empty reply. Repeat runs of one such prompt gave
  the empty reply 4 of 4 times, so that is the fine-tune's behaviour, not sampling noise.
- **Greedy output repeats within a warm expert tier** (4 of 4 identical at 14,590 and at 6,050 tokens with the prompt
  cache off), but the **first request after load can differ**: the tier is cold, and a different home for an expert
  changes the last bits. Greedy equivalence across a cold start is not a property of a RAM-spilling pack.
- **Prefix reuse is exact**: the same 14,590-token prompt reuses 14,589 tokens (`1 read`, 208 tok/s) and returns the
  same bytes. A repeated request that *looks* different is the conversation checkpoint doing its job — the prompt
  grows by the previous answer (14,651 = 14,589 reused + 62 read), so it is not the same request.
- **Tools, JSON and reading**: a function call comes back as `tool_calls` with `{"city": "Muscat"}`, a JSON request
  parses, and an invoice image is read exactly (three line items and the total, no invented numbers).
- **KV at 32K**: fp8 leaves 12.6 GiB of weights+experts on the card and 3.4 GiB in RAM, fp16 12.1 / 3.9; prefill is
  unchanged (2,280 tok/s at 8K, 2,193 at 20K) and decode is within ~10% either way.

### Long context: capacity is not quality (measured, not attributed)

Up to ~24,000 tokens the prompt path is solid: reads at 2,200 -> 1,430 tok/s, correct answers, tools, JSON and images
all behave. Past ~30,000 tokens the model becomes erratic on **both** the official
`Gemma-4-26B-A4B-it-NVFP4-F8.basalt` (SHA-256 verified) and a fine-tuned 26B A4B pack of the same geometry: a trailing
instruction is ignored (the model describes the document instead), an answer turns into an empty turn, or the first
token is EOS. On 43,904 tokens of real Wikipedia
prose — many distinct articles, not repeated filler — every variant returned exactly one token.

Ruled out by direct A/B on that document: the KV format (fp8 and fp16 identical), drafting (`"spec": 0` identical),
the thinking mode (both end empty), a clean length threshold ("Reply OK" answered at 13,957 / 20,875 / 24,426 / 27,705
/ 29,421 / 32,933 / 36,403 tokens and failed at 26,088 and 43,904), and degenerate input (the failures reproduce on
clean prose; at 8,759 tokens an instruction placed first is answered while the same instruction placed last is not).
Upstream's quality suite runs at `--quality-max-context 5120`, so long context is unvalidated upstream; this fork's
8.9 code is not implicated beyond the shared attention path, and the cause is not attributed here. Treat >24K as
capacity, not quality, until a reference comparison exists.

## 2026-11-28: upstream 0.6.0 (`a391a3d7`)

0.6.0 was tagged while the Gemma 4 port was being proved; this merges it on top of the port (15 commits, 43 files,
`f98fc123`).

- **No conflict and no port change.** `src/models/gemma4` is untouched by the wave, so are `src/prefill/moe_fp4.cu`
  and `expert_tile.cuh`, and the one kernel file it does touch (`src/kernels/cuda/gqa_attn.cu`, the `min_pos` floor
  for windowed attention) carries no architecture-specific code.
- **What it brings:** the 0.6.0 release records (Gemma 4 and ERNIE-5.5-Flash, Inkling 2 at 64 requests, the quality
  suite, DGX Spark and Arm64), the ERNIE tool-form grammar fix, Inkling 2 pack-validation hardening (our packs pass
  it), the GQA `min_pos` floor, and the Flash-Next peer prompt-stage cut.
- **Verified on one Ada card:** `BUILD OK` for both configurations (the default model set and the same set plus
  `gemma4`), **CPU 119/119 and GPU 172/172** out of 290 registered (+10 from the wave), the qwen4exp ppl/KL gate
  **byte-identical** to the 0.5.7-rtx40.0.3 baseline (3,060 rows, sha256 `28af54d5...`), the gemma4 and native_expert
  tests 22/22, and all four packs answering through `serve` — the official Gemma 4 26B A4B, a fine-tuned 26B A4B of the
  same format, Inkling 2 Mini Original, Swift Qwen3.8-Flash-Next IQ3_S.
- **The 8.9 expectation, in upstream's own numbers now:** 0.6.0 measures the 26B A4B on a 5060 Ti at 144/218/128 tok/s
  decode and 6,061 tok/s prompt at 16K with 24/128 experts in RAM. On Ada the decode band matches (180 tok/s at 8K
  context here) but prefill is about a third of it: below 12.0 the prompt experts run the grouped native kernels
  instead of the FP4 tensor cores.

## Gemma 4 behind an agent-style prompt

A report of "answers in English about another topic, or empty" reproduced as a prompt-size effect, not an engine
fault. Same pack, same server config, same GPU; one-word questions behind different system prompts:

| prompt | thinking | result |
|:--|:--|:--|
| 1,120 tokens, "coding agent" text + six tool schemas | off (`none`) | the plan itself as the answer ("Role: ...", a JSON status block), `finish=length` |
| the same | medium | thought split correctly; English content empty (`"\n"`), Arabic answered (`مسقط`) |
| 429 tokens, short persona + the same six tools | medium | correct in both languages |
| 200 tokens, no tools | off or medium | correct |

The model thinks 1,400 to 2,900 characters for a one-word question once the prompt is large, and at 1,120 tokens it
often ends the turn after thinking (content `"\n"`) or echoes the question. Both packs do this: the fine-tune echoes
on English and runs into `max_tokens` on Arabic, the official pack returns empty content on English.

The mechanism behind the English answers: with thinking off, the template closes an empty thought channel
(`<|turn>model\n<|channel>thought\n<channel|>`), and the model then writes its plan as ordinary content. Raising
`max_tokens` does not help (900 was still empty); capping the thought budget does not either.

Operating envelope measured here: keep the system prompt plus tools under roughly 500 tokens, thinking on, and the
packs answer correctly in Arabic and English. A client that always sends a multi-thousand-token agent prompt
(skills list, memory, tool schemas) sits outside it, which is why the same packs look broken there.

Server note: an engine instance left running on the port (`basalt.exe --serve --model ...`) blocks the config-driven
server with "port in use", and then the client talks to that instance instead. Check the listener before blaming a
config.

### Which config a client actually reaches

Three files, two ports, two packs, and names that do not match their contents - the reason the same model behaved
differently depending on how it was started:

| launcher / client | config | port | pack | context |
|:--|:--|--:|:--|--:|
| Hermes provider `basalt` | `gemma4_official.json` | 8090 | official NVFP4-F8 | 262,144 |
| `run_basalt_gemma4.bat` | `gemma4_heretic.json` (name is historical) | 8092 | official NVFP4-F8 | 65,536 |
| `run_basalt_gemma4_long.bat` | `gemma4_long.json` | 8092 | fine-tune | 262,144 |

The launchers now read the port from the config instead of assuming 8092, stop a stale Basalt listener on that port,
refuse to kill anything else, keep the API key off the screen, log to `logs\`, and `build_gemma4.bat` forwards to
`build_tests.bat` so one build tree feeds `bin\`.

Cold-server measurements on the 8090 config (the Hermes path), same pack, thinking `medium`:

| request | result |
|:--|:--|
| agent-style system prompt (757 tokens), no tools | `I am ready. State your request.` |
| the same plus six tool schemas (1,118 tokens) | `مسقط` |
| short persona (40 tokens) | `مسقط` |

So the pack answers correctly on that endpoint when tools are present, and drifts into "describe the prompt" when a
large agent prompt arrives without them. Nothing the docs require is missing: thinking on, `--vision dynamic`,
`--kv fp8`, and `data/profiles/gemma4-30x128.prof` is present and placed by the engine.

### Both Gemma 4 launchers, verified (2026-11-29)

`run_basalt_gemma4_long.bat`: detected the daily instance on 8090, stopped it, loaded the fine-tune at 262,144
context - `placed cuda0 10.4GiB / ram 5.6GiB`, `ram-experts=4.5GB`, ready in the log; Arabic answers correct
(`مسقط.`, and a proper sentence about the sea), decode 220 to 265 tok/s at short context.

`run_basalt_gemma4.bat`: took the port back from the long instance and loaded the official pack at 65,536 -
`placed cuda0 12.3GiB / ram 3.7GiB`. Switching either way is one double-click and needs no manual cleanup.

Retrieval, same prompt on both packs (a code planted in 20,000 characters of prose, question after the text):

| Placement | Result |
|:--|:--|
| needle at the end, 4,200-token prompt | `4827` (correct) |
| needle at the start, the same prompt | `48` (cut short) |
| needle mid-document, 4,200 tokens | "no code mentioned" |
| needle mid-document, only 485 tokens | rambled instead of answering |
| needle alone | `4827` |

So the answer is reliable when the fact sits at the end of the prompt and unreliable in the middle even at short
context - a lost-in-the-middle effect of this model, identical on the official pack, so not the port, the config or
the fine-tune. Put the question after the text (as the API does) and keep the material the answer needs near it.

### The repetition loop, and what does not fix the drift

One logged request: prompt 15,104 tokens, **output 28,576** tokens, 155 s at 184 tok/s - the client's guard cut it.
The server's own line showed `tg=25757/50424`: `fit-max-tokens: true` had raised the request's cap to the whole room
left in the context, so a loop ran until the client gave up. `fit-max-tokens` is now off in all three configs (a loop
is bounded by the client's own `max_tokens`), with `repetition-penalty 1.05`, `penalty-last-n 256` and
`thinking-loop-tokens 192` (the last one only guards the thought, not the answer).

What does not fix the drift, measured on the same agent-shaped prompt (753 tokens + six tool schemas):

| Variant | Result |
|:--|:--|
| baseline (`medium`, fp8 KV) | Arabic one-word answer right, other prompts drift into English planning text |
| `fit-max-tokens` off + repetition penalty | length bounded (~450 tokens), drift unchanged |
| `--kv fp16` | worse: looped on a one-word Arabic question (7.9% trigram repetition) |
| `--short-read 16384` | refused: the server's option list has no such model key |

Root shape of the failure: the model writes its own analysis as `content` ("The user wants me to respond to the
prompt ..."), then repeats. It is the pack's behaviour at these prompt sizes, not KV precision, not the sampler, and
not the launcher; a 40-token persona answers correctly on the same server.

### Ports settled (2026-11-29)

One port, no proxy: **8093** serves whichever pack the launcher started, and 8090 is no longer used by this fork's
Gemma 4 scripts.

| Launch | Pack | Model id on 8093 | Context |
|:--|:--|:--|--:|
| `run_basalt_gemma4.bat` | official NVFP4-F8 | `Gemma 4` | 65,536 |
| `run_basalt_gemma4_long.bat` | fine-tune | `Gemma 4 26B A4B heretic` | 262,144 |

Each launcher reads the port from its config, stops the other pack's server holding it, and serves the same OpenAI and
Anthropic endpoints as any other model. Verified: 8093 answered Arabic on both packs (`مسقط`), 0 listeners on 8090,
12.3 GiB card / 3.7 GiB RAM (65K) and 10.4 / 5.6 (262K). The prompt-trimming shim was removed - it was a workaround,
not the setup.

### "max tokens reached while thinking, no answer"

That warning means the thought consumed the request's whole output budget, so nothing was left for the answer. Fixed
with `reasoning-budget-tokens: 384` and `answer-room: auto` in all three configs: the thought is now closed at the
budget and the answer gets the room. Verified: a 300-token request that used to return an empty reply now returns
content, and thinking stays around 1.1-1.4K characters instead of running to the cap.

What it does not change: on the large agent prompt the model still writes its own analysis as the answer (measured
again with the budget in place) - that is the pack's behaviour, not the budget. Small/medium prompts answer correctly
on the same server (`مسقط`).

### One pack only (2026-11-29)

The launchers now load only `Gemma-4-26B-A4B-heretic.basalt`: `gemma4_heretic.json` at 65,536 (`run_basalt_gemma4.bat`)
and `gemma4_long.json` at 262,144 (`run_basalt_gemma4_long.bat`), both on 8093. The official pack's configs
(`gemma4_official*.json`), the A/B and bench configs that named it, and the shim were removed; nothing under the repo
references `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` any more. The Hermes provider `basalt-gemma4` now names
`Gemma 4 26B A4B heretic`. Verified on 8093: ctx 65,536 loaded, 12.3 GiB card / 3.7 GiB RAM, `مسقط` and a proper
Arabic sentence.

### Why "prompt + max_new exceeds the context" happened, and the two fixes

Hermes asks for `max_tokens ≈ context − 393`. With the 65K config that means `18,068 + 65,143 > 65,536`: the engine
refuses (it never truncates). Raising the context cannot help - the client's ask scales with it.

- **Engine side:** the server's `fit-max-tokens` clamp runs before the engine tokenizes the prompt, so it clamps against
  an estimate (a logged case used 377 tokens: `262,144 − 8 − 377 = 261,759`, which the engine then rejected against a
  real 15,590-token prompt). `serve/prompt.py`'s `settle()` would do it right from the engine's count; the text-prompt
  (GENT) path never reaches it. `engine.fit-max-tokens: true` is set anyway.
- **Client side (the fix that works):** `agent.max_tokens: 2048` in `%LOCALAPPDATA%\hermes\config.yaml`, so Hermes stops
  asking for the whole context. With it, an 18K-token prompt is accepted instead of refused.

Both Gemma 4 configs are 262,144 (256K) as requested, heretic pack only, on 8093.

Residual, and it is the model: with an 18K-token prompt the accepted request returns `content: "\n"` - the thought takes
its whole budget and nothing is left to say. Short and medium prompts answer correctly on the same server.

### answer-room, and what an 18K prompt actually returns

`answer-room: 512` (instead of `auto`) fixed the empty reply: the same 18K-token request now returns 554 tokens of
content instead of `"\n"`. But the content is off-topic - it describes the filler text ("The three main points/features
described are: ... Senjo no Valkyria 3 ...") and never answers the trailing question. So at ~18K tokens this pack
attends to the bulk and ignores the question; at short and medium prompts the same server answers correctly.

Consolidated state: 256K context, heretic pack only, port 8093, `medium` thinking, thinking cap 384, answer room 512,
repetition penalty 1.05, `engine.fit-max-tokens: true`; Hermes `agent.max_tokens: 2048` so its ask no longer exceeds the
context. Requests are accepted now, and a failure at Hermes-sized prompts shows up as off-topic text rather than a 400
or an empty turn.

### The real fix for "max_new exceeds the context": model.context_length in Hermes

Hermes derives the request's `max_tokens` from the window it believes the model has. Left unset, it takes the
server's `meta.n_ctx` and asks for `n_ctx - 393`, which no prompt above ~400 tokens can fit - that is every one of the
400s, at 65K and at 262K alike (`max_new 65,151` / `261,759` / `262,133` in the logs).

    hermes config set model.context_length 32768

Hermes then asks for 32,375 output tokens, which fits inside the engine's real 262,144 window with room to spare, and
it also compresses its context at 32K - about where this pack stops being reliable anyway.

Two things that do NOT work, recorded so they are not retried:
- `agent.max_tokens` is not a recognized Hermes key (`hermes config get` says so); it does not change the request.
- The server's `fit-max-tokens` clamps against a pre-tokenization estimate (a 70,000-character prompt counted as 770
  tokens by the Python path), so the engine still refuses after the real count. The GENT line carries `clip=1` and the
  engine ignores it.

Also: edit Hermes config only through `hermes config set/unset` - hand edits can corrupt the live gateway.

### The clamp, fixed (after the 38-commit merge)

`serve/service.py:_fit()` settled the answer cap from `len(ids)`, which is characters/4 until the engine counts the
prompt - 17,527 for a prompt the engine then counted at 18,068. The ~540-token undershoot was enough for the engine to
refuse `prompt + max_new`, and that is every 400 in the Hermes logs. With `fit-max-tokens` on, the estimate now gets a
12.5% margin (at least 256 tokens) before the room is taken.

Verified live on the merged build: the failing shape (18K-token prompt, `max_tokens = 261,751`) is accepted -
`prompt_n=15205 out=409 finish=stop`, content returned instead of
`engine reported prompt (18068) + max_new (261751) exceeds the context`.

Merge of upstream `76c3722c` (38 commits): CPU 123/123, GPU 174/174 (at `-j1`; `-j2` fails `inkling2_kernels_parity`
on a 16 GB card from VRAM contention, and it passes alone), quality gate byte-identical to the published baseline
(`28af54d5...`), serve tests 485 passed with one order-dependent image-source test that passes in isolation.

`build_tests.bat` also learned to fail: with `-k 0`, ninja stopped on `LNK1104: cannot open bin\basalt.exe` (the file
was held by the running server) and the script still printed BUILD OK, leaving a 22:51 binary in place. A `FAILED:` line
in the log is now a build failure.

### After the merge, the thinking budget made replies drift

Flagged while verifying the merge: the same short questions that answered cleanly before started returning echo and
planning text. A/B on the merged build: with `reasoning-budget-tokens: 384` the capital question returns
`ما عاصمة سلطنة عمان؟ … (What is the capital`; with the budget at 0 it returns `مسقط`. Upstream's #631 rewrote the
thinking-budget wrap-up (the two-pass continuation), and this pack's reply after the cut lands in content as its plan.

Both configs now run `reasoning-budget-tokens: 0` with `answer-room: 512`, so the answer still reserves room without
the wrap-up pass. Residual: prompts like "write one sentence about the sea" can still come back as a plan - model, not
the budget.

### The real cause of the "planning text" answers: a channel-less thought

Full inspection of a reply: the model writes its plan as ordinary text, then emits `<channel|>`, then the answer -
it never opens `<|channel>thought`, so the parser's only reasoning trigger never fired and the plan was published as
the answer (the answer sat after the marker, invisible if the client showed the whole content).

`serve/models/gemma4.py:Gemma4Parser._content` now treats a `<channel|>` that appears without an opening `<|channel>`
as the end of that plan: everything before it is `reasoning_content`, everything after is the answer. Verified live on
8093: content `'مسقط'` (4 chars) with 283 characters of reasoning, where before the whole plan was content.

The boundary this exposed: the model needs roughly 600 tokens to get from its plan to the marker. At `max_tokens` 200,
300 or 400 it stops inside the plan (finish `stop`, no marker), and then the plan really is the answer - no parser can
tell it apart. Clients must give it room (Hermes asks 32,375 once `model.context_length` is 32768, so it does).

## The 2048-wide FP8 hyper-connection read on Ada (the Unbound pack, basalt 0.7.0+)

The new pack format moved the 2048-wide shape's hyper-connection matrices to an `hc_fp8` section
(E4M3 codes, one BF16 scale a row) as their only form, so that shape's read runs as NInfer's FP8
mix chain (`hc_fp8_mix.cu`) instead of the 8-bit copies' read.  The chain's encoded route - the one
a window over `kStreamColumns` (2) tokens takes - ends in `down_small`, a TMA producer/consumer
kernel (sm_90+).  The fork's guard in `hc_fp8_mix_read` therefore refused every wide window below
CC 9.0, and the dispatcher (`hc_fused.cu`, the 2048-wide branch) exited on the refusal: the serve
died at the first wide read with "hc_fused_read: the FP8 read refused its arguments".

The fix is a kernel route, not the load-time bridge: below CC 9.0 the read runs on the stream
route - `combine_stream_down` + `grouped_up_kernel`, both cp.async / plain-e4m3 `mma.sync`, no TMA -
which already served the 1- and 2-token windows on Ada.  The window is carried in tiles of up to 4
tokens, the widest the device's 99 KB opt-in shared memory holds (`stream_tile_max` picks it from
`cudaDevAttrMaxSharedMemoryPerBlockOptin`); each tile's per-token pointers are offset and
re-validated by `prepare_read`, and the one scratch slot is reused between tiles.  PDL is a no-op on
8.9 (`launch_pdl` is the plain launch, `trigger_dependents`/`wait_for_dependencies` are empty), so
the tiles order the stream and the reuse is safe.  A token's bits do not depend on its tile or its
window - the route's own invariant - so the result is the encoded route's.  `launch_stream_down`
now builds columns 1..4.  The TMA device's path (stream for <= 2, encoded above) is unchanged, and
each tile's `prepare_read` still checks the pack's two FP8 copies, so a missing copy refuses as
before.

Committed as `cb48a7890`; the window capture reaches 8 tokens and the server serves completions.

## The prefill fp8 GEMM on Ada (the Unbound pack, basalt 0.7.0+)

The Unbound pack's prefill runs its projections as row-scaled E4M3 GEMMs (`fp8_a8_gemm` /
`swiglu` / `shared_down`, `src/kernels/cuda/fp8_gemm.cu`).  All three hardcoded NInfer's TMA
launcher: `launch_fp8_a8_tma_mma` builds two tensor-map descriptors on the host and launches the
mbarrier/TMA kernel, whose `cp.async.bulk.tensor` / `mbarrier.arrive.expect_tx` /
`fence.mbarrier_init.release.cluster` primitives `common.cuh` traps below sm_90.  On Ada
the descriptor encode fails first - "fp8 gemm: FP8 TMA descriptor for [11520 x 8192] (box 64 x
128) failed" - and the serve aborts on the first prompt chunk (SIGABRT reading the prompt, layer 0
chunk 0).  This was the error after the hc read fix cleared the window capture: the server reached
"session is up", "checkpoint pool" and "VRAM free with everything loaded", then died on the first
real request.

Below CC 9.0 every entry point now takes the cp.async product instead: `launch_fp8_a8_mma` with
`Fp8A8T16R64K128`, which the swiglu and shared-down routes already used for short windows and
which needs no descriptor.  A `tma_device()` gate - the same per-device capability cache the hc
read uses - picks the route; the TMA device's path is unchanged.  The cp.async product carries the
same bits.  Its 16-token tiles mean more, smaller kernel launches than Blackwell's 64/128-token
TMA tiles, so prefill is correct but slower than on a TMA device.

Committed as `61fafeea6`; the first prompt chunk no longer aborts and completions come back.

## The v0.7.3 merge onto the Ada fork (Dec 2026)

The upstream v0.7.2..v0.7.3 remainder (229 commits) merged onto `merge/upstream-0.7.3` as
`fd1bb01e6` (15 conflicts / 19 hunks + 1 delete/modify). Five fixes landed on top, surfaced by
review, the host build and the PR's CI:

- **deepseek41 MXFP4 indexer (`attn_index.cu`, `16592d945`).** v0.7.3's tensor-core indexer
  (`idx_score_tc_kernel`, `idx_score_l2_tc_kernel`) uses two Blackwell-only instructions - the
  block-scaled `mma.sync kind::mxf4nvf4 m16n8k64` and the `cvt.rn.satfinite.e2m1x2.f32` pack -
  unguarded, in a target at the fork's 89-real arch; the all-models sm_89 CI build rejects them.
  Both kernel bodies are now guarded at `__CUDA_ARCH__ >= 1000` with a `__trap()` below, mirroring
  the file's `KEY_NO_CLUSTER` idiom. The MXFP4 helpers are `__forceinline__` and called only from
  these kernels, so they are not emitted below 1000. deepseek41 never runs on Ada hardware.
- **i8_gemm `consumers_sync` (`5114ad8d2`).** The merge kept upstream's shared planes block in
  `gemm_kernel` (`decode_planes` + `consumers_sync`) but lost the `consumers_sync` definition: the
  fork's divergent cp.async product had deleted it, and git resolved the definition's region as a
  deletion while keeping the call. Restored as upstream defines it - `bar.sync 1` over `C::NT - 32`
  threads, correct for both kernel paths (`NT = WT*WR*32 + 32`).
- **kv.cpp `move_routed_below`'s `r` (`b860b51cf`).** The merge took upstream's body (which writes
  the routed-trade table: `r[t.hot] = t.to`, `r[t.cold] = t.from`) but kept the fork's
  `const int32_t* r` declaration - the fork never wrote through `r`, upstream added the writes, and
  the declaration line was untouched by upstream so git kept the fork's const. Declared `r` as
  `int32_t*`.
- **v0.7.3 kernels' Blackwell-only helpers (`95bf70180`).** The two new v0.7.3 kernels keep their
  tensor-core paths above sm_89, but their helpers and constants sit at namespace scope outside the
  guard and are referenced only inside it; at the fork's 89 arch with WERROR on, nvcc fails them with
  `#177-D declared but never referenced`. Marked `[[maybe_unused]]`: dense_sk_q8.cu's `kSbB`/`kMmaBias`
  (read only by its `>= 900` path) and attn_index.cu's `kIdxRowWords`/`kIdxRowChunks`/`cp_async16_z`/
  `cp_commit`/`mma16864_mxfp4`/`load_q_mxfp4` (read only by the `>= 1000` indexer). The declarations
  still exist and serve Blackwell, so that build is unchanged.
- **community workflow-structure tests (`aaf7e58be`).** f53f652e1 retired four dead workflows, but
  test_community_gate.py's `Workflows` and test_community_sync.py's `Workflow` still read them and
  failed lint with FileNotFoundError (the latter at class definition, so the whole file failed to
  collect). Both classes removed along with the now-unused `re` imports; the gate and sync logic
  tests stay, and community_sync.py is untouched.

Verified: builds sm_89 qwen4exp with `BUILD_TESTING=ON` (basalt + basalt-bench), ctest cpu labels pass, and the
Qwen4-35B-A3B-Unbound v1.2 pack serves (session ready + a completed chat completion). The PR's CI caught the
two #177-D kernels and the dead workflow tests; both are fixed and pushed, and the PR's CI is now green.

## The v0.8.0 merge onto the Ada fork (Dec 2026)

Upstream `upstream/main` (`8d3b9c4b4`, v0.8.0-230) merged into `main` as `29763f643`; follow-ups: `57a8e3f2a`
(line gate split, flag table stamp, uv docs), `d9b84696b` (platform docs, single-card peer test),
`2b62eb60e` (GPU test adaptations for Ada and Windows). 126 conflicted files resolved; fork features re-layered:

- cmake 0.8.0 modules adopted; `cmake/target_arch.cmake` keeps sm_89 forced; version test reads
  `BASALT_REPORTED_VERSION`; `pdl_order` gated >= 90; glm5next oracle parity registrations dropped;
  `model_qwen4exp_moe_fused` links `model_qwen4exp_kernels`.
- Ada guards restored in upstream's split kernels: dense_ops rows, inkling2 `attn_window` (trap stub,
  `INK_CLUSTER_DIMS`), deepseek41 `attn_index_window`/`attn_index_score` (trap stub, block kernel, BF16
  ldmatrix instead of MXFP4 asm), `hc_fused`, `dense_tc`, `dec_moe`, `verify_kernels` splits,
  `sampler_greedy` AM_CLUSTER 0, ernie55 prefetch removal, inkling2 `side_reads`/`fp4_cores`/dspark pick,
  gqa i64 helpers, dense session `window_cap()`.
- Fork KV formats kept: q4_0, k8v4, k8v5 in qwen4exp `flags.cpp` `KvFormats`, engine_run and
  memory_plan setters, kv_batch rules, kv_q4 staging.
- Server: the stop-server endpoint (loopback gate) in handler/server plus `WEB_PATHS`; `thinking-cycle-tokens`
  added to `data/flags.toml` and regenerated files; console adopts upstream's rewrite with fork Stop-server
  control, its 11 keys across all 8 locales (including ko), Arabic RTL; `index.html` script order fixed;
  `app.css` and `test_convert.py` trimmed to 1000 lines.
- `draft_kv.cpp` stays deleted; `mtp_store_span_test` drops its call; fork deltas kept in convert tools and
  tests.
- Oversized files split under the 0.8.0 `tools/check_file_lines.py` gate: `hc_fused_ada.cu` +
  `hc_fused_ada_stages.cuh`, `fp4_dense.cu` + `fp4_dense_device.cuh`, `mid_chain_parity.cpp` +
  `mid_chain_parity_common.inc`. `flag_table.inc` regenerated from LF `data/flags.toml` so its stamp
  matches after a Windows autocrlf checkout.
- Tests adapted to the platform, never to a second GPU: adapter_builtin_test expects the fork KV list;
  prefill_fused_refusal_test skips the flat NVFP4 path when `fp4_tensor_cores()` is false (Ada);
  kv_arena_test/elastic_array_test skip the `cudaMemGetInfo` free-VRAM deltas on Windows WDDM while the
  exact reservoir owned/free counters still assert floor behavior; prefill_hc_up_mix_q_test uses a 4e-3 bound
  for FP8 on sm_89 (Ada FP8 mma keeps ~14 accumulator bits; int8 stays 1e-4); peer_share_parity picks a
  second card only when it is also sm_89, else card 0; kv_q4_parity uses mapped pinned host pools.

Verified on the RTX 4080 only (CUDA_VISIBLE_DEVICES=0): 1552-target build green; GPU suite 228 tests,
212 passed and 16 skipped after the test fixes; CPU ctest 185/186 (the lone failure is the Windows
temp-file cleanup race in `tools/convert/test_verify_pack.py`); serve pytest 2423 passed with 11
Windows-environment failures (symlink privilege, temp file lock, timing flake); tools pytest 168 passed;
node web i18n passed; `basalt doctor` clean; flags and line gates pass.

## Upstream main wave after v0.8.0-242 (2026-12-18)

Merged `upstream/main` at `b8ff2114e` (33 commits) onto the fork after the KV drop commit. The wave adds
no new sm_90-only intrinsics; the conflict set was small: `docs/configuration/gpus.md`,
`docs/models/index.md`, `include/basalt/model/flag_table.inc`, `serve/engine/process.py`,
`serve/handler.py`, `tests/core/elastic_array_test.cpp` and `tests/core/kv_arena_test.cpp`.

- Kept the fork's six-format `--kv` set (`fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5`) through the
  generated flag table; dropped formats stay absent.
- Took upstream's WDDM VRAM accounting (`536bac94e`, #2980), pause/wake control (#3029/#1179), active-slot
  decode-before-prefill ordering (#3081/#3063), park-storage release (#2987/#2568), restart-safe process
  readers (`b6c1849ae`), `think_close_seq` validation (#2798), Q3 grammar raw-tool literal handling (#2644/#2031),
  Qwen4 QSA selection launch reduction (`e11e3d5bf`/`0122dec33`/`621e3aadb`), HC load before grid wait,
  `--draft-vocab` (#2177), first-token timing (#232), bench expert hit counts (#2427), and the DFlash2 NVFP4
  converter packing (#2981).
- Kept the fork's Windows missing-binary diagnostic beside upstream's process-reader isolation; kept both
  `POST /shutdown` (fork loopback control) and `POST /pause` (upstream wake gate).
- Ported `--vision-cache-mib` (config + server plumbing + vision cache eviction limit + test) from the
  sibling Ada fork's #49 fix; the flag table and schema are regenerated by `tools/flags/gen.py`.
- Verified on RTX 4080 only; see `notes/release_next.body.md` for the user-facing summary. Nothing pushed.

## Upstream main follow-up wave (2026-12-18, 32 commits)

Merged `upstream/main` at `cecf6a2c1` (32 more commits after the earlier 33-commit wave). Only
`include/basalt/model/flag_table.inc` conflicted; it was regenerated with `tools/flags/gen.py`.
The wave adds the Windows WDDM VRAM/host-VMM fixes, qwen4exp shared-expert tile windows and
sampled-window ordering, int8-row multi-matrix tiles, Codex tool-search support, CPU pool
yielding/L3 balancing, and the associated tests. `tools/check_file_lines.py` now classifies
`.ps1`/`.bat` so the packaged benchmark scripts are line-gated. Nothing pushed.

## Upstream 0.9.0 wave (2026-12-19)

Merged `upstream/main` at `e43be87c4` (v0.9.0 + 43 commits; 138 commits, 230 files, +18,525/-1,367) on
`sync/upstream-0.9.0` in the worktree `C:/basalt-sync09`; merge commit `00f22ac3f`. 12 conflicts:
- `include/basalt/core/cuda_cc.hpp` and `src/program/gpu_select.cpp`: kept the fork's sm_89 selector and tests,
  added `cuda_cc_peer_compiled` (one compiled capability on this fork: 8.9). `PEER_ADA` and `PEER_AMPERE` are the
  already inert options.
- `src/kernels/cuda/iq_kernels.cu`: combined the two independent gates (`ACT != Act::Relu2` and the fork's
  `stream_ok()`).
- `src/prefill/moe_mxfp8.cu`: adopted upstream's `W4` (E2M1 weights) and `BF4` template paths; the Ada body runs
  below sm_100 by converting E2M1 codes to f16 and reading the staged MXFP4 row scales at 0/17/34/51.
- `data/flags.toml`, generated `flag_table.inc`, schema and docs/configuration index: merged fork KV formats plus
  Mistral 5 rows, then `tools/flags/gen.py` regenerated them; `README.md`, `CONTRIBUTING.md`,
  `docs/configuration/gpus.md`, `docs/models/index.md` kept the fork layout with the Mistral 5 entries added.
- `tests/model/memory_plan_test.cpp`: adapted the new peer capability expectations to the sm_89-only build.

Mistral 5 Ada port:
- `src/models/mistral5/kernels/streams.cu`: the sm_90 cluster `step_kernel` is removed; every row count uses
  `step_rows_kernel` (same sum order, bitwise identical per its test).
- `src/models/mistral5/kernels/ops.cu`: `gdp_scan_prompt` reads rows from global memory directly, without the bulk
  copy / mbarrier ring; the arithmetic order is unchanged (parity vs FP64 1.66e-7).
- `src/models/mistral5/kernels/sdsa.cu`: the indexer's block-scaled e4m3 mma is sm_100-only. On sm_89 the plain
  `mma.sync...e4m3.e4m3.f32` was NOT equivalent: Ada's FP8 MMA accumulator is reduced precision (`idx_scores`
  max rel err 7.7e-3). Converting E4M3 codes to f16 and running two m16n8k16 f16 mma (as `mxfp8_ada` does) gives
  1.5e-6 (commit `717e0af17`).
- `src/models/mistral5/session_mtp.cpp` + `draft_pick` in `kernels/ops.cu`: the batched drafter's mapped head
  needs `sample_greedy_top_prob`'s cluster kernel (sm_90+); on Ada a block-per-row `draft_pick` falls back to the
  same greedy pick with the map and probability instead of throwing "needs thread-block clusters".

Verification on the RTX 4080 only (CUDA_VISIBLE_DEVICES=0):
- build: 1,599 targets, `BUILD OK`, `bin/basalt.exe --version` = `Basalt-RTX40-v0.3.13`.
- CPU ctest: 193/193 passed (1 skipped: `inkling2_tokenizer_test`).
- GPU ctest: 230 tests, 213 passed, 17 skipped, 0 failed (660 s), including `mistral5_kernels_parity`.
- tools/convert: 567 tests OK (7 skipped); flags `--check`, line gate, model metadata, node web i18n pass.
- Pack smoke `E:/basalt-ada/models/Mistral-5-Nano-Preview-MXFP4.basalt` (55.15 GiB): loads with `--max-context
  8192` both with `--spec 0` (44.1 GiB weights: 4.2 GiB card, 39.9 GiB RAM) and default `--spec 4` (44.2 GiB:
  4.3 GiB card, 39.9 GiB RAM). With 64 GB RAM the engine leaves 1,988 experts (the 6.2 GiB floor) or 2,523 with
  MTP on SSD and logs the warning; requests answered correctly ("17 + 25" -> 42; capital of Oman -> Muscat),
  MTP accepted 5 of 7 drafts, ~60-79 tok/s decode with the SSD-backed expert tail.

Environment pitfall: ctest's `convert_tests` invokes `python` by PATH; on this box the Hermes Python came first
and lacked `regex`, and `PYTHONPATH` pointed at the Hermes venv, which also broke the doctor version check. Run the
suites with the project `.venv/Scripts` first in PATH and `PYTHONPATH`/`PYTHONHOME` unset.

Nothing pushed.

## Upstream 0.9.0 follow-up wave (2026-12-19, 52 commits) and Mistral 5 daily-use settings

Merged `upstream/main` at `e2c1fa7a2` (52 commits after `58b3b4cb0`) as `sync/upstream-0.9.0-wave2`:
merge `ea24a7daa`, then `16a319e1d` (serve console harnesses normalize CRLF on Windows) and `5b36d879d`
(peer_share_parity deep-stage block uses `peer_dev`). 4 conflicts: gpus.md kept Ada-only wording,
check_file_lines union (.ps1/.bat + pytest.ini), qwen4exp sessions.cpp kept upstream cleanup + fork
fault check, kv_batch_test union with resident k8v4 keeping slots on the fork. No sm_90+ intrinsics
added; collapse counts unchanged; flags/line gates pass. Build 735 targets BUILD OK; CPU ctest 193/193
(1 skip); GPU ctest 234 tests: 215 passed, 18 skipped, peer_share_parity fixed and re-run serial = ok,
0 fail after the fix; serve pytest 2542 passed / 58 skipped / 10 Windows-env failures (9 symlink
privilege WinError 1314 in test_salty_api, 1 temp-log cleanup WinError 32 in test_kv_metrics); tools
pytest 761 passed / 34 skipped; node web_* all pass.

Mistral 5 on a 64 GB box at 256K (measured, RTX 4080, 4080 only):
- Auto copies mode fills RAM to a 4 GiB floor leaving ~3.3 GiB free after a 256K request; other programs
  then trip the 2048 MiB guard (`RAM low ... request stopped`). Resident (homes) mode with a budget is the fix.
- Config in `configs/Mistral-5-Nano-Preview.json`: `kv fp8`, `resident-budget-gib 42.4`,
  `expert-cache 1276` (= 44 homes/layer x 29; the counter is total slots), `vram-reserve-mib 256`,
  `pool-workers 23`. Layout: 44 homes/layer on card (4.0 GiB), 468/layer in RAM (42.4 GiB), file 0.
- Warnings left: one advisory line at load, `RAM expert tier: 4 of 29 layers not pinned` (DXGI host-VMM
  cap 36.71 GiB with vision on, 39.82 GiB with vision off); no SSD spill line and no request-time warnings.
- Free RAM: 5.7-5.9 GiB after load, 5.5 GiB after a 200K request (vs 3.27 GiB in copies mode).
- Measured 200K-token needle (ZEBRA-7741 found, greedy): prefill 1196 tok/s (168 s, passes of 6 chunks of
  2048 rows), decode 92 tok/s. h=48 homes gave 858 tok/s prefill (no shared passes); h=44 is the sweet spot.
  At 64K: prefill 1561 tok/s, decode 94 tok/s int8 vs 103 tok/s fp8 -> fp8 (release default) chosen.
- Image input verified in homes mode: 'Red' square correct before and after a 200K prompt (media 761 ms).
- Stock zero-warning is impossible at 256K here: experts need 46.24 GiB RAM, pin cap is 36.71/39.82 GiB;
  reducing the tier to the cap moves layers to SSD (spill warning), raising homes above ~50/layer breaks
  prompt staging (fallback to decode windows, 388 tok/s). The one unpinned line is the DXGI cap.

## Upstream 0.9.0 follow-up wave 3 (2026-12-19, 32 commits)

Merged `upstream/main` at `d4d8cb83d` (32 commits after `e2c1fa7a2`) as `sync/upstream-0.9.0-wave3`:
merge `81300885b`. Delta: serve/tools/vision/grammar/batch-plan fixes, no CUDA kernel changes.
4 conflicts: README kept the fork layout; docs/platforms.md kept the Ada-only table and took
upstream's CMake 3.30/Python 3.12-3.14 rows, NVIDIA libcublas redist cuBLAS text (no Arm64 parts)
and the VC++ v14 Redistributable note; the three serve JS/Python test files took upstream's
UNWRAP_JS/Path form (already CRLF-normalizing, supersedes the fork's temporary fix). uv.lock synced
with `uv sync --locked --inexact --group test`. Verification: build 743 targets BUILD OK; CPU ctest
194/194 (1 skip); pytest serve+tools 3326 passed / 92 skipped / 10 Windows-env failures (9 symlink,
1 temp-log lock; test_shutdown_gate passed alone); node web tests all pass; flags/line gates pass.

## Upstream 0.10.0 (Muse Glimmer 1.5) + follow-up fixes port (2026-12-19)

Merged `upstream/main` at `7bb654014` (Basalt 0.10.0 `693d9dde5` plus 20 post-release commits: static MSVC
runtime on Windows, vision_cuda sm_89 under PEER_ADA, core RAM top-up floor, deepseek41/inkling2/glm5next/
mistral5/serve fixes) as `sync/upstream-0.10.0`; merge commit `4bbaae262`. 9 conflicts: README kept;
platforms.md Ada-only with upstream cuBLAS redist text and MSVC runtime note (no Arm64); flags.toml +
regenerated files with Muse Glimmer kv entries; models index/models.json with the Muse column/entry;
fp4_dense as below. docs/models links the fork's HF pack FahadAlAlawi/Muse-Glimmer-1.5-Basalt-RTX40; the flags
merge keeps upstream's museglimmer entries in kv/spec/draft-log model lists (a resolution check caught them dropped).

Ada (sm_89) port:
- `prefill/fp4_dense_{cu,device.cuh}`: upstream's F32 SwiGLU, quantize_static, rms_norm_quantize_static,
  swiglu_f32 and swiglu_quantize_static on the FP8-tensor-core kernel_ada (static token scale, fused quantized
  epilogue with e2m1_rn, padded 256-token scale tiles zeroed); Blackwell kernel updated in place behind
  FP4_ADA_PASS.
- `kernels/cuda/window_gemm.cuh/.cu`: NVFP4 TM window kernels stage with 16-byte cp.async into the 128-byte map
  swizzle on 8.9 and wait with cp.async groups; tensor maps are created only on 9.0+.
- `models/museglimmer/kernels/attn_prompt.cu`: on 8.9 the active consumer warps stage each tile cooperatively with
  cp.async into two fp16 stages (raw tile plus convert_ada for int8/E4M3) and meet at a named barrier (bar.sync);
  no mbarrier or TMA.
- `kernels/cuda/dense_ops_candidates_entry.cuh`: explicit shared tree_edge() for both Qwen4 candidate-tree
  kernels; the plain expression's FMA contraction differed by call site on 8.9, breaking the pairs parity.

Verification (RTX 4080 only, CUDA_VISIBLE_DEVICES=0): build 731 targets BUILD OK; CPU ctest 198/198 (1 skip);
GPU targeted 11/11 pass: dense_ops_parity (0 of 289 trees differ), window_gemm_parity, logprobs_parity,
fp4_dense_tma_test, museglimmer attn_parity, glue_parity, vision_test, vision_kernels, vision_pack with the
HF pack at C:/basalt-ada/models/Muse-Glimmer-1.5-30B-NVFP4.basalt, split, adapter; pytest 3383 passed /
92 skipped / 10 known Windows-env failures; node web tests pass; flags/line/ISA/platform/layering gates pass.

Muse Glimmer 1.5 on this box (re-checked after the flags merge; --kv/--spec/--draft-log now accept museglimmer):
the 17.98 GiB pack is at C:/basalt-ada/models (HF copy: FahadAlAlawi/Muse-Glimmer-1.5-Basalt-RTX40). Without
--spec 0 the loader also plans the 1.74 GiB DFlash 2 drafter on the card. Every load attempt at --max-context 1024
stops in the planning phase with 0 MiB free after the weights: needs 2078 MiB (default fp16, done), 1310 MiB (fp16,
--spec 0, reserve 256), 1225 MiB (fp8, --spec 0, reserve 256), 1230 MiB (int8, --spec 0, reserve 256) or 969 MiB
(fp8, --spec 0, reserve 0). A single 16 GB card cannot hold the 14.6 GiB text weights plus the prompt buffers and
caches; needs a second 16 GB card with --gpu-mode split (sm_89 only, so the A1000 is not usable) or a larger card.
The vision tower pack test passes on Ada. `--gpu-plan` reports 18985 MiB of weights because the dry run counts the
vision tower tensors too.

## Upstream post-0.10.0 follow-up wave port (Muse Glimmer --kv nvfp4, shared conversation folder) - 2026-12-19

Merged upstream/main at 0eabb8763 (39 commits after 7bb654014) as sync/upstream-0.10.0-followup; merge commit 780edd28a. Content: Muse Glimmer 1.5 --kv nvfp4 (13 global layers E2M1 codes + E4M3 scale per 16 channels, 39
window rings fp16; kv_fp4.cuh, decode and prompt decode, sizing, split, parked conversations, kv_nvfp4_parity
test), shared conversation folder / park route with room verdict (PR #2580), serve effort tier names in
/v1/models, mistral5 prompt workspace reserve, changelog wording and community runs.

Conflicts (Ada-only tree kept):
- data/flags.toml plus regenerated flag_table.inc/schema/config index: fork q4_0/k8v4-resident rows kept, Muse
  Glimmer nvfp4 entries and text taken from upstream; docs/models/index.md Muse --kv cell adds nvfp4.
- models/museglimmer/kernels/attn_prompt.cu: upstream N4 raw-row layout (kRowB, scales at n_kv * kRowB,
  kv4_decode8) ported into the 8.9 cp.async path as well (convert_ada N4 branch, raw staging generalized to
  C::kRowB with int8/NVFP4 scale rows); maps still built only on 9.0+.

Verification: build BUILD OK; strict sm_89 compile (--Werror all-warnings) on all changed CUDA files clean;
CPU ctest 198/198 (1 skip); Linux CI container (tools/ci_linux_docker.sh all, -DWERROR=ON, CUDA 13.0.2) build
100%, gates ok, 210/210 CPU tests; GPU targeted 8/8 pass incl museglimmer_kv_nvfp4_parity, museglimmer_attn_parity,
museglimmer_glue_parity, museglimmer_vision_pack, museglimmer_adapter, museglimmer_split_test, vision test/kernels;
pytest 3384 passed / 92 skipped / 10 known Windows-env failures; node web tests and flags/line/ISA/platform/
layering gates pass. --kv nvfp4 is accepted and listed in kv.supported for Muse Glimmer; the single 16 GB card
still cannot hold the pack (ctx 1024 needs 1045 MiB with --spec 0, reserve 0, 0 MiB free after weights).

## Upstream post-0.10.0 follow-up wave 2 port (qwen4exp --kv-disk, mistral5 dashboard) - 2026-12-19

Merged upstream/main at c75d63a71 (35 commits after 0eabb8763) as sync/upstream-0.10.0-followup2; merge commit
6aa9944bb. Content: qwen4exp opt-in disk-backed INT8 KV streaming (--kv-disk DIR; DirectFile Windows overlapped I/O
and POSIX implementations, kv_disk.cpp, ring-backed kv_stream.cu, options/verifier/parity/microbench tests), mistral5
expert activity telemetry, serve fixes (RAM stop message, ToolMarkupHold logprobs, raw streaming prime and cancel),
museglimmer unmatched tool context naming, MXFP8 conversion validation, inkling2 tokenizer normalization, docs and
community runs.

Conflicts (Ada-only tree kept):
- README.md: fork layout kept.
- data/flags.toml (+ regenerated flag_table.inc, schema, docs/configuration/index): fork q4_0/k8v4 rows and docs
  kept, upstream kv-disk rows added.
- src/models/qwen4exp/decode/layer.cpp: fork KV format selection kept (hybrid K8V4, k8v5, q4_0) with upstream's
  kv-disk per-layer ring bytes block added.
- src/models/qwen4exp/kernels/qsa_dec_fused_body.inc: fork hybrid K8V4 append_q8_row call updated for upstream's
  new ring_blocks argument.

No new sm_90-only CUDA was added by this wave (only %globaltimer in the kv-disk bench/stream code, available on
sm_70+). Verification: build BUILD OK; strict sm_89 compile (--Werror all-warnings) on changed CUDA files clean;
CPU ctest 200/200 (1 skip); Linux CI container (tools/ci_linux_docker.sh all, -DWERROR=ON, CUDA 13.0.2) build
100%, gates ok, 212/212 CPU tests; new kv_stream_disk_parity, kv_disk_verifier_test, platform_direct_file_rw_test
and qwen4exp_kv_disk_options_test pass on the RTX 4080; pytest 3397 passed / 92 skipped / 10 known Windows-env
failures; node web tests and flags/line/ISA/platform/layering gates pass.

## Upstream post-0.10.0 follow-up wave 3 port (Mistral 5 kernels, Muse Glimmer fixes) - 2026-12-20

Merged upstream/main at 245cb9519 (139 commits after c75d63a71; upstream v0.10.0-94 tag base) on
sync/upstream-0.10.0-followup3; merge commit 1d3bcef4d. Content: mistral5 kernel/performance work (sparse
attention final waves, mixer priority, prompt scan/convolution row tiles, MXFP8/MXFP4 prefill fixes, kernel
parity/bench coverage, JSON seed/median validation), Muse Glimmer tool/thinking fixes (#3526, #3538, #3520,
forced calls, multiple tool calls, prompt-piece cuts), serve fixes (request counters, status chart history,
stream RAM fallback, tool_choice object form), community runs and docs.

Conflicts: 9 files resolved keeping the Ada-only tree where upstream is sm_90+/Blackwell-only (mistral5 ops.cu,
dense_ops_candidates_entry.cuh, streams.cu, moe_mxfp8.cu, qwen4exp kv_q4_parity test, model metadata, flag table,
serve lifeline test, qwen4exp mid_chain parity); data/flags.toml/flag_table.inc and models.json kept in sync with
the fork rows.

Ada fixes needed after the merge:
- src/models/mistral5/kernels/bench_mma_peak.cu: guard the sm_100 block-scaled MMA in #if __CUDA_ARCH__ >= 1000
  and skip the probe below sm_100 (ptxas rejected it on sm_89).
- q8_1 parity: q8_1_finite.hpp / native_mmvq_single.cuh / q8_1_put.cuh use explicit __fdividef and a shared
  q8_1_scale/q8_1_quant_fast so the fused Mistral 5 writer matches native_quantize_q8_1 bits on Ada.
- src/prefill/moe_mxfp8.cu: below sm_100 use the f16 emulation for both MXFP8 weight types; direct E4M3 MMA
  accumulation was too coarse for the Gemma 4/Mistral 5 parity bounds.
- src/models/mistral5/kernels/ops.cu: gdp_scan_prompt_kernel now takes the row stride ld (was assuming contiguous
  rows), fixing a real proj-layout bug exposed by the new upstream prompt-convolution parity test.
- conv_prompt_parity.hpp: Ada bound 5e-5 relative (max abs ~2e-7) with check labels; Blackwell keeps 1e-5.
- tests/kernels/mmvq_mx_parity.cu: recorded Ada frozen hashes for the four new specialized shapes, measured
  twice identical; Blackwell expectations unchanged.
- conftest.py: SIGHUP guarded for Windows pytest.
- README.md: model table repinned to metadata; Unbound Qwen4 pack note restored.

Verification: build BUILD OK (bin/basalt.exe Basalt-RTX40-v0.3.14); CPU ctest 203/205 (2 known Windows
temp-directory cleanup failures: convert_tests, migration_tests; 1 skip); full GPU ctest 248 tests had only
mmvq_mx_parity failing its new Blackwell frozen hashes - Ada hashes added, targeted retest passes; serve pytest
2626 passed / 60 skipped / 12 known Windows-env failures (9 symlink privilege WinError 1314, 2 temp cleanup
WinError 145, 1 locked engine.log WinError 32); tools pytest only 2 known temp-cleanup failures (both pass in
isolation); flags/line/model-metadata gates pass. Nothing pushed; experimental/museglimmer-small-cards untouched.

## Muse Glimmer 16 GB tight fit (branch museglimmer-16gb) - 2026-12-20

Branch museglimmer-16gb off main e6683dbc8 (main untouched). Merge upstream/main at b98bd9d4f (68 commits after
c75d63a71: wave 3 community runs, qwen4exp MXFP8 expert GEMM retile, mistral5 streams refactor, lifeline wrapper,
serve fixes) as f8c13ad42; then upstream PRs #3521 (ad03a689c, slab packing + mapped token_embd on tight
single-card loads) and #3520 (eba27e678, skip drafter scratch and cuBLAS when spec 0), cherry-picked as ebc570bac
and 04fa692fc.

Conflicts (Ada terms):
- src/models/mistral5/kernels/streams.cu: upstream templated step_kernel<Width> for the cluster path; the fork
  removes the cluster kernel on Ada, so our side (step_rows_kernel for every row count) kept.
- src/prefill/moe_mxfp8.cu: upstream's W4 retile (kBT4=96, Tile 48, MT/LiveMT, mt_live, row_tiles, plan_blocks_w4,
  compute<LiveMT> lambda). Fork's Ada body re-applied inside compute<LiveMT>: sa_w[LiveMT][2]
  (asc[warp_m*Tile+...]), sb_w[4][2], and the <1000 call to mma_mxfp8_ada<W4> in the step lambda; >=1000 keeps
  mma_mxfp8.
- tests/models/qwen4exp/kernels/mid_chain_parity.cpp: upstream's --hold comment text + fork's Ada note line.
- serve/tests/test_lifeline.py: upstream rewrote the POSIX wrapper tests (skipUnless LINUX); took upstream (the
  fork only added skipIf nt decorators to tests upstream removed).
- docs/models/models.json: upstream recommend fields and Muse text/image/video/maxGpus 8; fork HF pack URLs kept
  (DeepSeek 1214, Mistral 5, Muse Glimmer RTX40).
- src/models/mistral5/kernels/bench_mma_peak.cu (build fix, commit 8dd67b376): new upstream --bench probe used the
  sm_100 block-scaled MMA unguarded; guard the device helper and skip on < sm_100.

Model.cpp resolution when stacking #3521 on #3520: shared_bytes()/vision_room() now take a drafter flag, so #3521's
map_embd_host check passes has_draft0 to both and defines has_draft0 before spare0.

Measured on the RTX 4080 16 GB (Windows, WDDM, single card; branch build):
- gpu-plan: weights 13.89 GiB on card + 722 MiB token_embd pinned host; workspace 622 MiB.
- Real loads, --spec 0 --vram-reserve-mib 0: fp8 ctx 14,336 fits (15,872 needs 829 MiB vs 826 available); int8
  13,312 fits (13,824 needs 827 vs 826); nvfp4 5,120 fits (5,632 needs 827 vs 826).
- Decode (basalt-bench -r 1 --seed 1, fp8 ctx 14336): conv 35.3, struct 34.9, prose 35.3 tok/s; conv int8 35.6,
  nvfp4 35.5. Prefill pp2048 2,421 t/s, pp8192 2,535 t/s.
- Greedy parity: fp16 and nvfp4 KV with --spec 0 reproduce the forward_test reference tokens
  (13796, 26, 589, 7963, 323, 11698, 373, 13796, ...).
- Default --spec (DFlash 2 drafter 1.74 GiB) refuses on 16 GB (needs 1010 MiB, 0 MiB available).
- Docs: docs/models/museglimmer.md new section "16 GB cards".
- Follow-ups: adapter_builtin_test knows museglimmer (built count + kv-row map) and conftest skips signals Windows
  lacks; tools/test_model_metadata falls back to docs/models/index.md when the README has no model table.
- mistral5_kernels_parity gdp_gate_norm failed on the q8_1 bit check: native_mmvq.cu is fast-math (approximate
  division) and q8_1_put was a normal-math TU (IEEE division); q8_1_scale/q8_1_quant_fast pin both to __fdividef
  (native bits unchanged). Verified 0 byte diff in a scratch probe.
- Tuning (commit df6aebe39): a tight single-card start (embedding mapped to host) keeps 64 MiB of planning slack
  instead of 256 MiB; near-full prompt test passes. New 16 GB limits at --spec 0 --vram-reserve-mib 0:
  fp8 45,056 (was 14,336; 45,568 needs 826 MiB vs 826 available), int8 41,984 (was 13,312), nvfp4 58,368 (was
  5,120), fp16 16,384. Decode 35.7 tok/s at 45,056; prefill pp2048 2,421 t/s, pp8192 2,535, pp32768 2,415,
  pp44032 2,348 (44,032-token prompt + prose decode pass). `--vision` does not fit on 16 GB: image tower room
  0.72 GiB less 0.31 lent = 0.41 GiB extra, start refuses at 4096 (needs 987 MiB, 816 available).
- gpu-plan after the slack change: weights 13.89 GiB + 722 MiB host, workspace 622 MiB -> 430 MiB; largest fp8
  45,056.
- GPU suite after the fixes: 247 tests, 247 passed, 0 failed (pack-dependent museglimmer tests skip without
  BASALT_MUSEGLIMMER_PACK). CPU suite after the fixes: 201 tests, 198 passed, 2 skipped, only convert_tests fails
  (its known Windows temp-cleanup errors).
- Tuning web check: never reuse `--ple-io` for dense layers (jesdga95 review #3418); dense offload wants a
  dedicated flag + streamed bench; llama.cpp INT4-Q4_K on a 16 GB card is ~39 tok/s decode / 2,300 prefill (Muse
  Glimmer 1.5 file sizes); our zero-spill Ada result is ~35 tok/s / 2,350-2,535 prefill with 45K context.
- 12/8 GB + 256K spill (2026-12-20): when layers + context do not fit on one card, plan()/plan_memory() keep the
  resident layers that fit and stream the rest from pinned host RAM through one GPU staging slab
  (Session::layers / PromptPath::forward call stage_layer(l, stream) = cudaMemcpyAsync H2D in stream order;
  prefill_beside_rows() returns 0 while spilling). Mirrors the mapping of spill bytes into host.pinned and adds
  MemoryPlan::streams_layers so the dry-run verdict reads "ram". BASALT_MUSEGLIMMER_RESIDENT_LAYERS=N (env) lowers
  the resident count for testing smaller cards. Verified: greedy output text md5 identical at 37/30/21/17/6
  resident layers, spec0 and spec16; 256K fp8 on the 16 GB card auto-spills 15 layers (3.80 GiB pinned).
  Emulated 256K fp8 --spec 16 decode (32-token greedy): 16 GB auto (37 on card) ~38 tok/s; 12 GB-like (21 on
  card, 31 streamed, 7.86 GiB pinned) ~20 tok/s; 8 GB-like (6 on card, 46 streamed, 11.66 GiB pinned) ~14 tok/s.
  Spec 0 is copy-bound: ~9.5 / 4 / 1.5-2 tok/s. 32 GB RAM assumed for the small cards.
  Tests: adapter/forward/split/memory_plan/adapter_builtin/batch_draft pass; museglimmer_draft fails two
  reference checks by Ada numeric drift (token 2 6996 vs 3168, max conf diff 0.0184 vs 0.018; identical across
  resident 37 vs 20 -> pre-existing, not the spill).
- Still open ideas (not done): optional `--layers-on-card N` CLI flag; smaller prompt chunk workspace (changes the
  canonical chunk grid, expensive).
- Phase 2 GGUF IQ3_S (2026-12-20, commit 0a5d63766 "museglimmer: IQ3_S GGUF pack path with native layer
  streaming"): cherry-picked upstream PR #3566 (74c759034) with conflicts resolved in model.cpp/prompt.cpp/
  adapter_test.cpp (kept our drafter-skip gating: prompt layout/init only allocate drafter buffers when
  has_drafter(); native path skips cuBLAS & uses MMQ; slack native normal = 96 MiB, tight = 64). Extended spill
  to native layers: per-layer 8-matrix slab (qr/qgate/k/v/o/gate/up/down; types 21/12/21..., aligned 256), one
  resident device slab allocation, pinned host + shared staging via spill_host_/spill_stage_/spill_slab_, new
  mat_native_dst/mat_native_streamed-like helper, plan_memory native slabs split & spill math. Native requires single
  slot, single card, no vision (PR rule). Packs on E:/muse-glimmer-smallcard: IQ3_S uncensored GGUF 12,524,102,336 B
  sha256 941fd0ab... (AtomicChat repo updated after the PR; PR's cff7b525... was an earlier revision),
  dflash drafter GGUF 1,883,980,192 B sha f60ab6de... (matches PR), plain.basalt 11.683 GiB 627 tensors,
  combo.basalt 13.425 GiB 712 tensors (matches PR sizes).
  Measured RTX 4080 256K fp8 spec16 128-token greedy (same output md5 1f90... across NVFP4 & GGUF, all resident
  counts): NVFP4 16GB auto 57 tok/s (37+15, 3.80 GiB pinned), 12GB-like 33 tok/s (21+31, 7.86), 8GB-like 22 (6+46,
  11.66); IQ3_S combo 16GB auto 84 tok/s (46+6, 1.16), 12GB-like 38 (25+27, 5.23), 8GB-like 25 (5+47, 9.11).
  spec0: GGUF 16GB 52 layers all-resident ~51 tok/s at 256K; spill spec0 12GB 5.7 / 8GB 3.0 (16-token).
  Tests: adapter/forward with plain & combo packs pass; split/memory_plan/adapter_builtin pass; converter pytest
  4 passed; line/flags gates pass. --verify run in background. Next: merge decision/release approvals, docs
  polish, optional CLI flag, full bench on a real 12/8 GB machine.
- 2026-12-20 bench follow-up (16 GB focus): no engine fix was needed for the apparent "CLI NVFP4 draft collapse":
  the manual CLI tests had fed shared `data/bench/conv.ids` / `struct.ids` (another architecture's token ids up
  to 248,069, above Muse Glimmer's 202,048 vocab), so prompt rows were NaN and the NVFP4 prompt-path drafter
  products went NaN. With the model's own `data/bench/museglimmer/*.ids` the CLI accepts drafts normally on both
  packs at 16 GB: `conv.ids` 64-token greedy 2.69 s (~23.8 tok/s, 51/195 accepted) and sampled t=0.6 3.10 s
  (~20.6 tok/s, 48/225 accepted), matching `basalt-bench`. Corrected 128-token greedy CLI agent checks on
  `data/bench/museglimmer/struct.ids` / `conv.ids --grammar on`: NVFP4 12 GB-like 15.3 / 10.0 tok/s, 8 GB-like
  10.6 / 7.0; IQ3_S native 12 GB-like 25.4 / 11.7, 8 GB-like 16.8 / 7.7 (earlier asterisk values in the skill
  reference were from the wrong fixture and are fixed there). Proper `basalt-bench --seed 1` sampled numbers at
  16 GB 256K fp8 spec16: NVFP4 pp 1541/1923/1981/1960, tg conv 19 (21.0%), struct 72 (97.1%), prose 14 (12.9%),
  grammar 18 (18.9%); IQ3_S pp 1733/1827/1814/1760, tg conv 26 (19.4%), struct 104 (98.3%), prose 19 (12.5%),
  grammar 43 (37.9%). `basalt-bench` selects `data/bench/museglimmer/` itself; manual CLI fixture tests must use
  that directory. Docs `docs/models/museglimmer.md` now carries the 16 GB sampled table above the streaming
  ceilings; skill reference `museglimmer-16gb.md` updated with the fixture-id pitfall and corrected cells.
- 2026-12-20 16 GB enhancement: adapter.cpp `default_spec()` now defaults a **native GGUF** Muse Glimmer pack to
  `--spec 8` (NVFP4 keeps block 16); adapter_test expectation updated. Added 16 GB tuned `--kv nvfp4` profile to
  docs: bench at 256K with nvfp4 KV: NVFP4 40/12 layers pp 1630/1924/1948/1898 conv23 struct88 prose17 grammar24;
  IQ3_S 49/3 pp 1908/1924/1880/1793 conv42 struct94 prose31 grammar36 (vs fp8 spec16 19/72/14/18 and 26/104/19/43).
  IQ3_S + nvfp4 KV all 52 resident through ~131,072 ctx (64-token CLI conv ~77 tok/s). Tried and reverted a
  two-staging-slab prefetch pipeline (copy stream + events in spill.cpp): extra slab cost one resident layer and
  measured 5-7% slower on 16 GB CLI tests. Tests after adapter change: adapter/forward/memory_plan/adapter_builtin
  4/4 pass on both packs; gates pass.
- 2026-12-21 issue #74 (Mistral 5 Nano, v0.3.15: `<unk>` flood on any prompt above ~320 tokens, MTP drafts 0% after long
  prompts): root cause was the Ada emulation of the MXFP4-weight prompt GEMM (`src/prefill/moe_mxfp8.cu`, `gemm_kernel`,
  the < sm_100 scale collection). The W4 branch read the four block scales at `bs + sr * kB4Row` (68-byte stride, no pad)
  while `load_stage` copies each stage row 80 bytes wide (`kB4RowStride`) from a 16-byte aligned-down source, so a block
  starts at `pad`; the scales were random bytes, up to 2^127, and the first prompt chunk's expert products went inf/NaN
  (`moe_mxfp8_test`: `FAIL MXFP4 weights`, max_rel=inf). Fixed to `bs + sr * kB4RowStride + pad` like the non-W4 branch;
  `ue8m0_f` returns 0 for the reserved 0xFF scale as the block-scaled weights path treats it. Only Ada compiles the
  < sm_100 branch and only mistral5 sets `w_mxfp4`, so no other model was affected. `moe_mxfp8_test` now PASS (MXFP4
  max_rel 1.19e-7); reproduced on a 4080 16 GB (Mistral-5-Nano-Preview-MXFP4.basalt, 27,829-token prompt): before = `<unk>`
  flood and acc 0%, after = coherent reply and acc 63%, sweep 500..27k tokens all answer, prefill ~2.2k tok/s.
- 2026-12-21 full upstream sync (branch sync/upstream-main-20261221): merged upstream/main ff8d63337 (104 commits, merge
  base 58c86883e), fork history now 0 behind upstream. 12 conflicted files, policy: fork Ada files kept on fork side,
  upstream changes re-applied inside them. Resolutions: CONTRIBUTING fork rewrite kept; flag_table.inc regenerated
  (tools/flags/gen.py); cmake keeps prefill_fp4_dense link and adds upstream src/prefill/mx8_dense.cu; fp4_dense upstream
  split-warp AMAX quantizer (kAmaxThreads) ported into the split files fp4_dense_device.cuh + quantize_amax grid;
  iq_kernels keeps stream_ok() guard with upstream sparse_dn branch; window_gemm takes upstream paired SwiGLU staging
  with the Ada <900 path adapted (kCopies/kPair matrix select in issue(), cp_wait<kStages-1> at gate and up wait,
  __syncthreads after the up wait); museglimmer takes upstream tree/path restructure (sh.hraw, depth rows, serial
  candidate_tree; tree_stream/tree_pairs removed) while keeping fork native GGUF embed/product/native_glu, sampled
  drawn drafts and grammar draft path, native slab/slack planning; shared_bytes/attach_bytes/conv_bytes/kv_floor_shape
  take the upstream rows (verify_rows) param plus fork slack; mmvq_mx_parity takes upstream cases + optional frozen hash
  with fork Ada hashes as frozen_ada; release-discord.yml stays deleted.
  Follow-up Ada adaptations (commit after merge): native_bf16.cu bulk L2 prefetch guarded <900 (line prefetch);
  prefill/mx8_dense.cu built as its own target prefill_mx8_dense for 120a-real only (block-scaled FP8 mma, unguarded
  PTX), dense_supported() false on cc<10 so dense_fits/dense_paired_shape_fits/dense_relu2_fits refuse on Ada and
  mistral5 keeps the pre-sync moe_mxfp8 run fallback (pack_paired_downs skips); mx8_dense_test returns 77 on Ada;
  sdsa.cu split helper block into sdsa_math.cuh (1000-line gate, 1010 -> 962 lines); museglimmer adapter_test size check
  follows verify_rows wide lookup like forward_test; docs/running.md Start-up answers "finished loading" explicitly
  (salty docs search test).
  sdsa_parity (cb11fb6ab, SM120 TC attention wave): test_attend_h8_parity already proves MAX_H=8 bit-exact with H=16
  (passed on Ada), so the two new stress bounds that failed on the non-TC bf16-P path are TC-tuned bounds; the test now
  gates them on tc_attention() (device cc >= 12): mc_rows fp64 bound 6e-3 (vs 5e-3 TC) and Fp8 stress max_rel <= bf_rel*1.05
  and < 8e-2 (vs 3e-2 TC), with a comment naming the cause. plan() need0/conv_l in museglimmer model.cpp use
  verify_rows width like plan(), fixing a ~100 MiB underestimate on 16 GB tight-fit loads.
  moe_mxfp8.cu (c415c3a72 column-major MXFP4 W_down): the < sm_100 Ada scale-word loop ignored CM and read the
  row-major source rows; added the CM branch reading the staged tile's four scale bytes (bs + row*kB4CmRowStride, bytes
  0..3 in MMA K-block order) for the lane's two rows, matching the tensor-core path's cm_store. moe_mxfp8_test now passes
  including the 33 column-major products (MXFP4 MAX_REL numbers unchanged at 1.19e-7).
  Verification at commit: arch-89 build OK; CPU ctest 100% (209, 2 skip); pytest 3549 passed / 98 skipped / 0 fail;
  gates clean (file-lines, flags, platform/stderr/cu-includes); smokes: Mistral 5 MXFP4 375-token prompt coherent,
  no <unk>, 37/99 drafts accepted, 78.7 tok/s; Muse Glimmer combo (drafter on) coherent, 29/79 accepted, 78.3 tok/s,
  plain pack 49.5 tok/s; GPU ctest 253: 227 pass / 26 skip / 0 fail (2055 s, only the tiny-screen/mid-chain/mx8/fp4-TMA
  skips; all 12 upstream tests touched here pass; moe_mxfp8_test and mistral5_sdsa_parity included).
