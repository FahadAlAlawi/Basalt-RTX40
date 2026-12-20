# Basalt-RTX40 v0.3.15

Upstream sync: 56 commits after v0.10.0-233 (upstream `58c86883e`, including 0.10.0 Muse Glimmer 1.5 and follow-up fixes) merged into the Ada fork with the small-card Muse work retained.

## In this release

- **Muse Glimmer 1.5 30B**: NVFP4 and dense STQ (`PAIR1`) packs, DFlash 2 drafting, vision and video, plus native IQ3_S GGUF conversion with `--vision-from` for text + vision.
- **16 GB Muse path**: mapped token embedding, packed layer slabs, layer streaming, native GGUF default `--spec 8`, tight-fit shared-memory slack, NVFP4 KV profile.
- **Upstream 0.10.0**: Muse Glimmer 1.5, Mistral 5 attention/drafting speedups, server and tool-call fixes, peer-mode improvements, model and converter fixes.
- **Ada fixes**: STQ prompt kernels stay on the FP16 path on sm_89; `mma_mxfp8` block-scaled path is guarded to `__CUDA_ARCH__ >= 1000`; STQ prompt parity test gates MXFP8 cases to sm_100+.

## Verification

- Build: `scripts/build_tests.bat` -> BUILD OK.
- Muse focus tests: `museglimmer_*`, `adapter_builtin_test`, `mmvq_mx_parity` (see verification log).
- Smoke: Muse IQ3_S text-only and text + vision packs served at 262144 context, `--kv nvfp4`, `--spec 8`, `--vram-reserve-mib 0`; both loaded and answered.

## Known limitations

- README performance tables are still the v0.3.13 measurements; benchmark refresh is postponed until after release.
- Muse STQ MXFP8 prompt kernels require sm_100+; Ada uses the FP16 kernels.

## Release

- Version: `Basalt-RTX40-v0.3.15`.
- Release is created as a draft and left unpublished.
