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

Performance and speed test results are published in the [latest release notes](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest), with the benchmark setup and hardware listed there.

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

## KV cache formats

Six KV-cache formats are available across supported models. The
available formats and behavior depend on the model family.

| Format   | Bytes per cell per layer | KV at 256K (Qwen4-35B-A3B) | General use                                     |
|:---------|-------------------------:|---------------------------:|:------------------------------------------------|
| `fp16`   |                    2,048 |                   5.44 GiB | Maximum fidelity; default                       |
| `int8`   |                    1,056 |                   3.02 GiB | Recommended balance                             |
| `nvfp4`  |                      576 |                   1.85 GiB | Compact cache                                   |
| `q4_0`   |                      576 |                   1.85 GiB | Rotated 4-bit cache                             |
| `k8v4`   |                      816 |                   2.44 GiB | Compact cache with supported resident streaming |
| `k8v5`   |                      928 |                   2.71 GiB | Compressed on-card cache                        |

Formats as of **Basalt-RTX40 v0.3.21**:

| Model family | `--kv` formats |
|:-------------|:---------------|
| Qwen4-35B-A3B | `fp16` (default), `int8` (recommended), `nvfp4`, `q4_0`, `k8v4`, `k8v5` |
| Qwen3.8-Flash-Next | `fp16` (default), `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5` |
| Qwen3.8-27B, Qwen3.6-35B-A3B | `fp16` (default), `int8`, `nvfp4`, `k8v5` |
| DeepSeek-V4.1-Flash | `fp8` (default), `fp16` |
| Hy4-flash, Hy4.1-flash | `fp16` (default), `fp8`, `int8` and `nvfp4` (experimental), `f32` |
| Inkling 2 Mini | `fp16` (default), `fp8`, `int8`, `nvfp4` |
| ERNIE-5.5-Flash | `fp8` (default), `fp16` |
| Gemma 4 | `fp16` (default), `fp8` |
| Mistral 5 Nano | `fp8` (default), `int8` |
| Muse Glimmer 1.5 | `fp16` (default), `int8`, `fp8`, `nvfp4` |
| GLM-5.3-Flash | no `--kv` (the caches are fp32) |

Sizes and formats as of **Basalt-RTX40 v0.3.21**.

`--kv-resident` takes a cell count, `host` (Mistral 5 Nano, Muse Glimmer
1.5) or `auto` (Muse Glimmer 1.5), and its supported batch modes differ
by format. In particular, `k8v5` does not support `--kv-resident`;
`k8v4` has separate resident and streamed behavior; `--kv-disk DIR`
backs streamed `int8` / `fp16` blocks on disk.

For KV format compatibility details, see the [Qwen4-35B-A3B
guide](docs/models/qwen4-35b-a3b.md). For speed, memory use and
quality, see the [latest release
notes](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest).

------------------------------------------------------------------------

## Offline benchmark (Windows)

The Windows release archive includes a click-to-run benchmark at its
root:

- `Run-Basalt-RTX40-Bench.bat` - double-click it to start
- `Basalt-RTX40-offline-bench-v1.ps1` and `Basalt-RTX40-offline-bench-v1-lib.ps1` - the script and its helper (keep them together)

**What it gives you**

- **A menu, no flags needed** - Standard, Quick check, Decode only, Prefill only, Custom workload, or a Hardware report of the machine.
- **Comparable numbers** - the Standard workload is fixed: 8K / 16K / 32K prefill and `conv` / `struct` / `prose` decode, 3 passes, seed 1, 262,144 context (the first pass is the cold pass and is excluded from the warm average).
- **Automatic setup** - lists the models in `models\` (and any folder given with `-ModelsDir`), asks the engine which KV formats the chosen model accepts, and lets you pick one.
- **Live progress** - one status line on the console shows the current step (for example `Step 3/12: prose (pass 1/3)`) and the elapsed time.
- **Local report files** - writes the raw JSON, a GitHub Markdown table, an X post draft and the full bench log into `benchmarks\` on your machine.
- **Scriptable** - every choice has a parameter (`-Preset`, `-ModelPath`, `-Kv`, `-Prompts`, `-Tasks`, `-Reps`, `-MaxContext`, `-Seed`, `-Concurrency`, `-Spec`, `-EngineArgs`, ...), plus `-NonInteractive` for unattended runs.

**How to run**

1. Put your `.basalt` model files in the `models\` folder next to the scripts (or press `M` in the model menu to enter another path).
2. Double-click `Run-Basalt-RTX40-Bench.bat`.
3. Pick a mode (`1` Standard, `2` Quick check, ...), then the model from the list and the KV format.
4. Wait for the run to finish: the console shows the summary and asks whether to save the files to `benchmarks\`.
5. Choose `[1] Run another test` or `[2] Exit`.

From PowerShell, a quick non-interactive check:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -Preset Quick -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8
```

See [Offline benchmark](docs/offline-benchmark.md) for modes, parameters,
non-interactive use and output details.

**Sharing results** - the benchmark is offline only: results stay on your
machine and this fork does not collect or publish them. Do not submit runs
from Basalt-RTX40 to the upstream Basalt community benchmark table
(`jesdga95/basalt`); it takes Blackwell runs measured on upstream's own `main`
branch. `basalt-bench --community` is that table's preset and is refused in
this fork.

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
