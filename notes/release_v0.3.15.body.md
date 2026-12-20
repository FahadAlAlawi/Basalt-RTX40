**Basalt-RTX40 v0.3.15 is here: Muse Glimmer 1.5 30B support with ready-made 16 GB IQ3_S packs, plus upstream 0.10.0.**

## What's New

- **Muse Glimmer 1.5 30B (new)**: 30B dense model with text, images and video, DFlash 2 drafting and up to 1M context. Ready-made 16 GB IQ3_S packs (text-only and text + vision): [normal](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40) and [uncensored](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40). NVFP4 and dense STQ (`PAIR1`) packs also supported; see the [Muse Glimmer guide](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/main/docs/models/museglimmer.md).
- **Upstream 0.10.0 sync**: 56 upstream commits including faster Mistral 5 attention and drafting, Responses API thinking fixes, tool-call fixes, peer mode improvements and model fixes.
- **Ada updates**: the STQ prompt path stays on the FP16 kernels and the MXFP8 block-scaled path is gated to sm_100+.

## Performance

Muse Glimmer 1.5 30B IQ3_S (text only) on an NVIDIA GeForce RTX 4080 16 GB, 256K context, `--kv nvfp4 --spec 8`, `basalt-bench --seed 1`:

| Metric | Result |
|---|---:|
| Prefill 2K / 8K / 16K / 32K | 2199 / 2154 / 2089 / 1969 tok/s |
| Decode: conversation | 63 tok/s |
| Decode: structured | 131 tok/s |
| Decode: prose | 45 tok/s |
| Decode: grammar | 62 tok/s |

**Basalt-RTX40 v0.3.15**
