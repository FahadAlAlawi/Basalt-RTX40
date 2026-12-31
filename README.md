# Basalt-RTX40

### High-performance local AI inference for NVIDIA RTX 40-Series GPUs.

**Basalt-RTX40** is an independent Ada Lovelace (`sm_89`) adaptation of
[Basalt](https://github.com/jesdga95/basalt), bringing advanced local
LLM inference to NVIDIA GeForce RTX 40-Series desktop and laptop GPUs.

Run modern AI models on your own hardware with optimized CUDA execution,
speculative decoding, multi-agent batching, flexible memory management,
and OpenAI-compatible and Anthropic-compatible APIs.

<p align="center"><a href="https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest"><strong>Download Latest Release</strong></a>  ·  <a href="docs/running.md">Getting Started</a>  ·  <a href="docs/models/index.md">Supported Models</a>  ·  <a href="docs/configuration/index.md">Configuration</a></p>

------------------------------------------------------------------------

## See Basalt-RTX40 in action

<div align="center">
  <img src="docs/img/EN_web.webp" alt="Basalt-RTX40" width="400" />
  &nbsp;
  <img src="docs/img/AR_web.webp" alt="Basalt web in Arabic" width="400" />
  <br />
  <img src="docs/img/Benchmark_EN.gif" alt="Benchmark in action" width="700" />
  <br />
  <img src="docs/img/basalt-qwen4-35b-a3b.webp" alt="Benchmark" width="400" />
</div>

## Why Basalt-RTX40?

Basalt-RTX40 brings Basalt’s inference capabilities to NVIDIA Ada
Lovelace GPUs, with a focus on making powerful local models practical on
RTX 40-Series hardware.

| Capability                 | What it means                                                                                                       |
|:---------------------------|:--------------------------------------------------------------------------------------------------------------------|
| **RTX 40-Series support**  | Adapted for NVIDIA Ada Lovelace (`sm_89`) GPUs.                                                                     |
| **Flexible KV cache**      | **6 cache formats** let you balance memory use, precision and performance on supported models.                      |
| **Speculative decoding**   | Supports model-specific drafting paths, including DFlash 2, MTP and other supported drafters.                       |
| **Modern model support**   | Supports Qwen, Gemma, DeepSeek, Mistral, Inkling, GLM, ERNIE, Muse Glimmer and other model families.                 |
| **Complete serving stack** | OpenAI-compatible and Anthropic-compatible APIs, tool calling, thinking controls, vision and supported video input. |
| **Arabic web console**     | Built-in Arabic interface with right-to-left layout, alongside English and other languages.                                             |
| **Local inference**        | Run models on your own hardware rather than relying on a hosted inference service.                                  |

## Performance

The following results are from the **latest Basalt-RTX40 release**,
measured on an NVIDIA GeForce RTX 4080 16 GB.

### Latest release benchmark

| Model / Pack | Prefill 32K (tok/s) | Decode: Conversation (tok/s) |
|:-------------|--------------------:|-----------------------------:|
| Swift-Qwen4-35B-A3B NVFP4 (int8 KV) | 15,373.9 | 273.5 |
| [Qwen4-35B-A3B NVFP4](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-NVFP4.basalt) (int8 KV) | 15,328.0 | 268.7 |
| Qwen4-35B-A3B GSQ-RCO-IQ3_S (int8 KV, MTP) | 11,107.7 | 272.0 |
| [Qwen4-35B-A3B MXFP8](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-MXFP8.basalt) (int8 KV) | 12,069.4 | 197.6 |
| [Inkling 2 Mini](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40/blob/main/Inkling-2-Mini-NVFP4-MX8.basalt) (fp8 KV) | 6,274.5 | 152.4 |
| [Qwen3.8-Flash-Next UD IQ3_XXS](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40/blob/main/Qwen3.8-FN-UD-IQ3_XXS.basalt) (int8 KV) | 3,959.0 | 93.8 |
| Swift Qwen3.8-Flash-Next IQ3_S (int8 KV) | 4,370.3 | 96.0 |
| [Mistral 5 Nano Preview MXFP4](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40) (fp8 KV) | 6,393.3 | 86.7 |
| [Muse Glimmer 1.5 30B IQ3_S](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40) (nvfp4 KV, spec 8) | 1,820.2 | 60.3 |
| [Gemma 4 26B A4B](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40/blob/main/Gemma-4-26B-A4B-it-NVFP4-F8.basalt) (fp8 KV) | 7,967.6 | 210.4 |

<sub>Warm/steady-state top speeds using the latest release binaries on an RTX
4080 16 GB; the cold startup pass is excluded. Results depend on the
model pack, quantization, KV format, context length and hardware
configuration. See the
<a href="https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest">latest
release notes</a> for the full benchmark methodology and results.</sub>

### Qwen4-35B-A3B KV cache benchmark (latest release)

Measured on the same RTX 4080 16 GB with the Qwen4-35B-A3B NVFP4 pack,
262,144 context. Rows are sorted by KV cache VRAM at 256K, highest to
lowest.

| KV format | KV cache VRAM at 256K | Prefill 8K / 16K / 32K tok/s | Decode conv / struct / prose tok/s |
|:----------|----------------------:|-----------------------------:|-----------------------------------:|
| `fp16` | 5.29 GiB | 11,375 / 14,438 / 14,814 | 263.6 / 563.6 / 210.1 |
| `int8` | 2.90 GiB | 11,461 / 14,936 / 15,328 | 280.7 / 589.3 / 217.1 |
| `k8v5` | 2.60 GiB | 10,863 / 14,253 / 14,787 | 260.8 / 564.4 / 211.6 |
| `k8v4` | 2.33 GiB | 11,136 / 14,520 / 15,434 | 247.7 / 567.5 / 221.2 |
| `nvfp4` | 1.75 GiB | 11,364 / 14,660 / 15,528 | 274.1 / 587.3 / 219.6 |
| `q4_0` | 1.75 GiB | 11,239 / 14,590 / 15,353 | 280.5 / 584.8 / 214.6 |

### Benchmark hardware

- **GPU:** NVIDIA GeForce RTX 4080, 16 GB
- **CPU:** Intel Core i9-14900K
- **RAM:** 64 GB DDR5
- **OS:** Windows 11
- **Build:** latest Basalt-RTX40 release

> Benchmark results are measurements from one hardware configuration.
> They are not guaranteed performance figures for every RTX 40-Series
> GPU.

## Supported GPUs

Basalt-RTX40 targets NVIDIA Ada Lovelace (`sm_89`).

### Desktop

- GeForce RTX 4090
- GeForce RTX 4080 SUPER
- GeForce RTX 4080
- GeForce RTX 4070 Ti SUPER
- GeForce RTX 4070 Ti
- GeForce RTX 4070 SUPER
- GeForce RTX 4070
- GeForce RTX 4060 Ti
- GeForce RTX 4060

### Laptop

- GeForce RTX 4090 Laptop GPU
- GeForce RTX 4080 Laptop GPU
- GeForce RTX 4070 Laptop GPU
- GeForce RTX 4060 Laptop GPU
- GeForce RTX 4050 Laptop GPU

### Workstation and data-center Ada GPUs

- NVIDIA L4
- NVIDIA L40
- NVIDIA L40S
- NVIDIA RTX 6000 Ada Generation

## Supported models

Basalt-RTX40 supports the following model families and packs.
Availability of specific features, quantization and context sizes
varies by model.

- [Qwen4-35B-A3B](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40)
- [Qwen3.8-Flash-Next](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40)
- Qwen3.8-27B
- Qwen3.6-35B-A3B
- [DeepSeek-V4.1-Flash](https://huggingface.co/FahadAlAlawi/DeepSeek-V4.1-Flash-1214-Basalt-RTX40)
- Hy4-flash
- [Inkling 2 Mini](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40)
- [Gemma 4](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40)
- ERNIE-5.5-Flash
- GLM-5.3-Flash
- [Mistral 5 Nano](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40)
- [Muse Glimmer 1.5 30B](docs/models/museglimmer.md)

Mistral 5 Nano Preview is available as a 55.15 GiB MXFP4 pack from [FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40). It runs on 16 GB RTX 40-Series cards with expert homes in system RAM, and supports text, images (`--vision dynamic`), tool calling, MTP drafting and context up to 1,048,576 tokens; see the [Mistral 5 Nano guide](docs/models/mistral5.md).

Muse Glimmer 1.5 30B supports text, images and video with DFlash 2 drafting. NVFP4 and dense STQ (`PAIR1`) packs are available, and ready-made 16 GB IQ3_S packs are published as [normal](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40) and [uncensored](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40), each with text-only and text + vision files; see the [Muse Glimmer guide](docs/models/museglimmer.md).

DeepSeek-V4.1-Flash packs are available from [FahadAlAlawi/DeepSeek-V4.1-Flash-1214-Basalt-RTX40](https://huggingface.co/FahadAlAlawi/DeepSeek-V4.1-Flash-1214-Basalt-RTX40): `DeepSeek-V4.1-Flash-1214-UD-IQ1_M` (about 260 GB) and the two-part native MXFP4 pack `DeepSeek-V4.1-Flash-1214-01` + `-02` (about 511 GB), each with the tokenizer, Engram table, DSpark drafter and vision projector.

See the [Models documentation](docs/models/index.md) for supported
packs, architecture details, context limits, drafting, vision and
KV-cache support.

## Quick start

The following is the high-level setup path. For platform-specific
commands and complete instructions, follow the [Running Basalt
guide](docs/running.md).

### 1. Download Basalt-RTX40

Download the [latest
release](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest)
for your platform and extract the archive.

### 2. Install the requirements

Make sure you have:

- An NVIDIA RTX 40-Series GPU or another supported Ada GPU.
- A compatible NVIDIA graphics driver.
- CUDA Toolkit 13, including the CUDA libraries required by the release
  (`cublas64_13.dll` and `cublasLt64_13.dll` on Windows).
- Windows x64 or a supported Linux environment.
- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/) for the local server (run `uv sync` in the archive to make its `.venv`).
- Enough system RAM and storage for your selected model.

**Important:** The release archive does not include the CUDA libraries.
A driver-only installation is not sufficient.

[Download the NVIDIA CUDA
Toolkit](https://developer.nvidia.com/cuda-downloads).

### 3. Download a model

Choose a compatible `.basalt` model pack. Check its quantization and
memory requirements against your GPU, system RAM and storage.

For available packs and sources, see the [Models
documentation](docs/models/index.md).

Community GSQ-RCO GGUFs can be converted using the bundled
`tools/convert/convert.py`. See [Model Files](docs/model-file.md) for
requirements and instructions.

### 4. Configure and launch

Set the model path and inference options in your configuration, then
start the server using the included startup script or the command for
your platform.

- [Configuration guide](docs/configuration/index.md)
- [Example configurations](docs/configuration/examples.md)
- [Running Basalt](docs/running.md)

### 5. Connect and start chatting

Open the local web console in your browser, or connect your preferred
application through the OpenAI-compatible or Anthropic-compatible API.

------------------------------------------------------------------------

## Memory management

Basalt uses multiple memory tiers to make larger models practical when
their data cannot all fit in GPU VRAM.

| Memory tier    | Role                                                                       |
|:---------------|:---------------------------------------------------------------------------|
| **GPU VRAM**   | Holds GPU-resident model data and inference resources for fast access.     |
| **System RAM** | Accommodates additional model data beyond available VRAM.                  |
| **NVMe SSD**   | Provides an additional storage-backed tier for supported memory workloads. |

This allows model data to be distributed across available hardware
resources. Actual performance depends on memory bandwidth, PCIe transfer
speeds, storage performance, model architecture, quantization and
context length.

## KV cache formats

Six KV-cache formats are available across supported models. The
available formats and behavior depend on the model architecture.

| Format   | Bytes per cell per layer | KV at 256K (Qwen4-35B-A3B) | General use                                     |
|:---------|-------------------------:|---------------------------:|:------------------------------------------------|
| `fp16`   |                    2,048 |                   5.44 GiB | Maximum fidelity; default                       |
| `int8`   |                    1,056 |                   3.01 GiB | Recommended balance                             |
| `nvfp4`  |                      576 |                   1.85 GiB | Compact cache                                   |
| `q4_0`   |                      576 |                   1.85 GiB | Rotated 4-bit cache                             |
| `k8v4`   |                      816 |                   2.44 GiB | Compact cache with supported resident streaming |
| `k8v5`   |                      928 |                   2.71 GiB | Compressed on-card cache                        |

`--kv-resident` behavior and supported batch modes differ by format. In
particular, `k8v5` does not support `--kv-resident`; `k8v4` has separate
resident and streamed behavior.

For KV format compatibility details, see the [Qwen4-35B-A3B
guide](docs/models/qwen4-35b-a3b.md). For speed, memory use and
quality, see the [latest release
notes](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest).

------------------------------------------------------------------------

## Offline benchmark (Windows)

The Windows release archive includes `Run-Basalt-RTX40-Bench.bat`,
`Basalt-RTX40-offline-bench-v1.ps1` and its helper
`Basalt-RTX40-offline-bench-v1-lib.ps1` at its root. Double-click the
batch file and pick a mode from the menu (Standard, Quick check,
Decode only, Prefill only, Custom, or a Hardware report), then a model
from `models\` and a KV format detected from the engine itself. It
runs the fixed 8K/16K/32K prefill and `conv`/`struct`/`prose` decode
workload for 3 passes, seed 1, writes raw JSON, a GitHub Markdown
table, an X post draft and the full bench log into `benchmarks\`, and
keeps one live status line on the console while a run is going.

See [Offline benchmark](docs/offline-benchmark.md) for modes, parameters,
non-interactive use and output details.

## Model packs and sources

Model packs are maintained by their respective authors and communities.
Refer to each source for pack availability and licensing.

| Model | Context | Input | Available pack(s) | Source |
|:------|:--------|:------|:------------------|:-------|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | text, image, video | `Qwen3.8-FN-NVFP4-DQ6_K`, `Qwen3.8-FN-UD-IQ3_XXS` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | text, image | `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`, `DeepSeek-V4.1-Flash-1214-01` + `-02` | [Hugging Face](https://huggingface.co/FahadAlAlawi/DeepSeek-V4.1-Flash-1214-Basalt-RTX40) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | text, image, video | `Qwen3.8-27B-QUASAR-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | text, image, video | `Qwen4-35B-A3B-NVFP4`, `Qwen4-35B-A3B-MXFP8`, `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40), [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | text, image, video | `Qwen3.6-35B-A3B-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | text, image | `Hy4-flash-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | text, image | `Hy4.1-flash-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt); [convert from BF16](docs/models/hy41-flash.md#pack) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | text, image | `Inkling-2-Mini-NVFP4-MX8` | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | text | `ERNIE-5.5-Flash-Preview-MXFP4` | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| [Gemma 4](docs/models/gemma4.md) | 262K | text, image | `Gemma-4-26B-A4B-it-NVFP4-F8`, `Gemma-4-31B-it-NVFP4-F8`, `Gemma-4-12B-it-F8` | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | text | `GLM5.3-Flash-UD-IQ1_S`, `GLM5.3-Flash-UD-IQ2_XXS` | Converted from Unsloth GGUFs |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | text, image | `Mistral-5-Nano-Preview-MXFP4` | [Hugging Face](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | text, image, video | `Muse-Glimmer-1.5-30B-NVFP4`, `Muse-Glimmer-1.5-30B-STQ-*`, `Muse-Glimmer-1.5-30B-IQ3_S*` | [Hugging Face](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-Basalt-RTX40), [STQ packs](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt), [IQ3_S](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40), [IQ3_S uncensored](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40) |

Qwen4-35B-A3B Unbound v2.0 (`Qwen4-35B-A3B-Unbound-NVFP4`, `NVFP4-PLE-Q8_0`, `MXFP8`, `MXFP8-PLE-Q8_0` packs): [Hugging Face](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Unbound-v2.0-Basalt-RTX40).

## Documentation

| Guide                                                    | Description                                  |
|:---------------------------------------------------------|:---------------------------------------------|
| [Getting Started](docs/running.md)                       | Run the server and start chatting.           |
| [Configuration](docs/configuration/index.md)             | Configure models and inference options.      |
| [Example Configurations](docs/configuration/examples.md) | Ready-to-use configuration examples.         |
| [Supported Platforms](docs/platforms.md)                 | Platform-specific information.               |
| [Models](docs/models/index.md)                           | Model packs, capabilities and compatibility. |
| [Model Files](docs/model-file.md)                        | Model file formats and conversion.           |
| [Building from Source](docs/building.md)                 | Build Basalt-RTX40 yourself.                 |
| [Offline Benchmark](docs/offline-benchmark.md)           | Windows benchmark runner and its outputs.    |

## Project background

Basalt-RTX40 is an independent fork of
[Basalt](https://github.com/jesdga95/basalt), adapted and maintained to
bring its inference capabilities to NVIDIA Ada Lovelace GPUs.

Special thanks to the original Basalt contributors and the projects that
make this work possible:

- [Basalt](https://github.com/jesdga95/basalt)
- [Strata](https://github.com/Niko1221/Strata)
- [Infernix](https://github.com/Wallawalla47/Infernix)
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)
- [NInfer](https://github.com/Neroued/ninfer)

## License

MIT License. See [LICENSE](LICENSE) for details.
