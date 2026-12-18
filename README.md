# Basalt-RTX40

### High-performance local AI inference for NVIDIA RTX 40-Series GPUs.

**Basalt-RTX40** is an independent Ada Lovelace (`sm_89`) adaptation of
[Basalt](https://github.com/jesdga95/basalt), bringing advanced local
LLM inference to NVIDIA GeForce RTX 40-Series desktop and laptop GPUs.

Run modern AI models on your own hardware with optimized CUDA execution,
speculative decoding, multi-agent batching, flexible memory management,
and OpenAI-compatible and Anthropic-compatible APIs.

<p align="center"><a href="https://github.com/FahadAlAlawi/Basalt-RTX40/releases/latest"><strong>Download Latest Release</strong></a>  ·  <a href="docs/running.md">Getting Started</a>  ·  <a href="docs/models/index.md">Supported Models</a>  ·  <a href="docs/configuration/index.md">Configuration</a></p>
<p align="center"><a href='https://ko-fi.com/T3V62CB4CM' target='_blank'><img height='36' style='border:0px;height:36px;' src='https://storage.ko-fi.com/cdn/kofi6.png?v=6' border='0' alt='Buy Me a Coffee at ko-fi.com' /></a></p>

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
| **Modern model support**   | Supports Qwen, Gemma, DeepSeek, Inkling, GLM, ERNIE and other model families.                                       |
| **Complete serving stack** | OpenAI-compatible and Anthropic-compatible APIs, tool calling, thinking controls, vision and supported video input. |
| **Arabic web console**     | Built-in Arabic interface with right-to-left layout, alongside English and other languages.                                             |
| **Local inference**        | Run models on your own hardware rather than relying on a hosted inference service.                                  |

## Performance

The following results are from the **Basalt-RTX40 v0.3.13** release,
measured on an NVIDIA GeForce RTX 4080 16 GB.

### Latest release benchmark

| Model / Pack | Prefill 32K (tok/s) | Decode: Conversation (tok/s) |
|:-------------|--------------------:|-----------------------------:|
| [Qwen4-35B-A3B NVFP4](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-NVFP4.basalt) (int8 KV) | 11,960.9 | 190.3 |
| [Qwen4-35B-A3B MXFP8](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-MXFP8.basalt) (int8 KV) | 10,469.1 | 162.0 |
| [Inkling 2 Mini](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40/blob/main/Inkling-2-Mini-NVFP4-MX8.basalt) (fp8 KV) | 4,910.4 | 172.4 |
| Swift Qwen3.8-Flash-Next IQ3_S (int8 KV) | 4,636.6 | 96.9 |
| [Qwen3.8-Flash-Next UD IQ3_XXS](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40/blob/main/Qwen3.8-FN-UD-IQ3_XXS.basalt) (int8 KV) | 4,597.5 | 82.9 |
| [Gemma 4 26B A4B](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40/blob/main/Gemma-4-26B-A4B-it-NVFP4-F8.basalt) (fp8 KV) | 1,872.5 | 205.1 |

<sub>Warm/steady-state top speeds using the v0.3.13 binaries on an RTX
4080 16 GB; the cold startup pass is excluded. Results depend on the
model pack, quantization, KV format, context length and hardware
configuration. See the
<a href="https://github.com/FahadAlAlawi/Basalt-RTX40/releases/tag/Basalt-RTX40-v0.3.13">v0.3.13
release notes</a> for the full benchmark methodology and results.</sub>

### Qwen4-35B-A3B KV cache benchmark (v0.3.13)

Measured on the same RTX 4080 16 GB with the Qwen4-35B-A3B NVFP4 pack,
262,144 context. Rows are sorted by KV cache VRAM at 256K, highest to
lowest.

| KV format | KV cache VRAM at 256K | Prefill 8K / 16K / 32K tok/s | Decode conv / struct / prose tok/s |
|:----------|----------------------:|-----------------------------:|-----------------------------------:|
| `fp16` | 5.44 GiB | 11,242 / 11,810 / 11,767 | 206.6 / 516.5 / 171.1 |
| `int8` | 3.01 GiB | 11,152 / 12,014 / 11,961 | 190.3 / 517.3 / 162.8 |
| `k8v5` | 2.71 GiB | 10,682 / 11,678 / 11,758 | 207.7 / 508.8 / 166.1 |
| `k8v4` | 2.44 GiB | 10,933 / 11,997 / 12,091 | 205.4 / 503.4 / 172.9 |
| `nvfp4` | 1.85 GiB | 10,723 / 11,810 / 11,901 | 215.3 / 522.8 / 164.0 |
| `q4_0` | 1.85 GiB | 10,891 / 11,963 / 12,069 | 187.8 / 509.6 / 172.2 |

### Benchmark hardware

- **GPU:** NVIDIA GeForce RTX 4080, 16 GB
- **CPU:** Intel Core i9-14900K
- **RAM:** 64 GB DDR5
- **OS:** Windows 11
- **Build:** Basalt-RTX40 v0.3.13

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

> **Architecture note:** This fork targets Ada (`sm_89`). RTX 50-Series
> / Blackwell users should use the [original Basalt
> project](https://github.com/jesdga95/basalt).

## Supported models

Basalt-RTX40 supports the following model families and packs.
Availability of specific features, quantization and context sizes
varies by model.

- [Qwen4-35B-A3B](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40)
- [Qwen3.8-Flash-Next](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40)
- Qwen3.8-27B
- Qwen3.6-35B-A3B
- DeepSeek-V4.1-Flash
- Hy4-flash
- [Inkling 2 Mini](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40)
- [Gemma 4](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40)
- ERNIE-5.5-Flash
- GLM-5.3-Flash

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
guide](docs/models/qwen4-35b-a3b.md). For v0.3.13 speed, memory use and
quality, see the [v0.3.13 release
notes](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/tag/Basalt-RTX40-v0.3.13).

------------------------------------------------------------------------

## Offline benchmark (Windows)

The Windows release archive includes `Run-Basalt-RTX40-Bench.bat` and
`Basalt-RTX40-offline-bench-v1.ps1` at its root. Double-click the
batch file to pick a model from `models\` and a KV format detected from
the engine itself. It runs the fixed 8K/16K/32K prefill and
`conv`/`struct`/`prose` decode workload for 3 passes, seed 1, and writes
raw JSON, a GitHub Markdown table and an X post draft into `benchmarks\`.

See [Offline benchmark](docs/offline-benchmark.md) for parameters,
non-interactive use and output details.

## Historical extended benchmark archive (v0.3.6)

The tables below preserve the earlier extended benchmark run using a
fixed **v0.3.6** baseline. They are useful for comparing model behavior
under that specific test setup; they are not the latest release
benchmark.

<details>
<summary>

<strong>Benchmark setup and methodology</strong>

</summary>

### Hardware and software

- **GPU:** NVIDIA GeForce RTX 4080, 16 GB (16,376 MiB), driver 621.47,
  power limit 320 W.
- **CPU:** Intel Core i9-14900K.
- **RAM:** 64 GB DDR5.
- **OS:** Windows 11.
- **CUDA runtime:** 13.5.
- **CUDA toolkit:** 13.0.88 (per benchmark metadata).
- **Build under test:** `Basalt-RTX40-v0.3.6`.
- **Source tag:** `e315f17f8`.
- **Executables:** `bin/basalt.exe` and `bin/basalt-bench.exe`.

### Test settings

| Setting         | Value                                                                          |
|:----------------|:-------------------------------------------------------------------------------|
| Engine context  | `--max-context 262144` (256K), `--max-running 1`                               |
| KV              | Model default for served reads; benchmark default (`fp16`) for benchmark rows  |
| Drafting        | Each model’s default; `--spec` not passed                                      |
| Prefill         | `basalt-bench --model PACK -p <depths> -t conv -r 1 -o json`                   |
| Served read     | One server request per pack, prompt sized to approximately 0.93 × target depth |
| Decode at depth | Follow-up turn in the same conversation (warm KV), `max_tokens 96`             |
| Cache           | Every served read reported `cached=0`                                          |
| Unload          | Each run terminated; GPU memory verified back at 0 MiB before the next pack    |

### Measurement terminology

- **Cold Prefill:** Prompt processing measured using `basalt-bench`.
- **Served Read:** Prompt processing through the running Basalt server,
  with prompt caching disabled.
- **Warm-Context Decode:** Generation in a follow-up turn using the
  existing conversation KV state.
- **TTFT:** Time to First Token, measured from the engine’s `s1 done`
  log line.
- **Conversational / Structured / Prose:** The three generation fixtures
  reported by the benchmark.

</details>
<details>
<summary>

<strong>Model benchmark matrix</strong>

</summary>

| Pack                                            | Size (GiB) | Quant / KV     |   Draft | Prefill 32K (tok/s) | Decode Conv. / Struct. / Prose (tok/s) | Read ~34K                             | Load (s) | Memory placement                                           |
|:------------------------------------------------|-----------:|:---------------|--------:|--------------------:|:---------------------------------------|:--------------------------------------|---------:|:-----------------------------------------------------------|
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`            |      17.16 | NVFP4 / fp16   |  spec 7 |         1,831 ± 1.6 | 204 / 317 / 171                        | 34,381 tok @ 1,787 tok/s, TTFT 19.4 s |      9.0 | 9.4 VRAM + 6.6 RAM                                         |
| `Inkling-2-Mini.basalt`                         |      18.26 | NVFP4 / fp16   | spec 16 |        4,084 ± 38.8 | 156 / 352 / 111                        | 36,196 tok @ 4,399 tok/s, TTFT 8.4 s  |      9.0 | 1.9 VRAM + 15.1 RAM                                        |
| `Qwen4-35B-A3B-NVFP4.basalt`                    |      32.02 | NVFP4 / fp16   |  spec 8 |       10,996 ± 28.2 | 247 / 513 / 212                        | 33,137 tok @ 10,659 tok/s, TTFT 3.2 s |     21.0 | 13.2 VRAM + 6.4 RAM + 10.7 n-gram; 256K KV 5.4 GiB elastic |
| `Qwen4-35B-A3B-Unbound-NVFP4.basalt`            |      32.02 | NVFP4 / fp16   |  spec 8 |       10,980 ± 46.0 | 250 / 511 / 198                        | 33,137 tok @ 11,060 tok/s, TTFT 3.1 s |     18.0 | Same as above                                              |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS.basalt`          |      81.59 | IQ3_XXS / fp16 |  spec 8 |        2,269 ± 54.7 | 100 / 175 / 99                         | 33,230 tok @ 3,701 tok/s, TTFT 9.1 s  |     30.0 | 12.8 VRAM + 38.9 RAM                                       |
| `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.basalt` |      81.74 | Swift / fp16   |  spec 8 |       3,862 ± 154.3 | 77 / 158 / 78                          | 33,166 tok @ 3,679 tok/s, TTFT 9.1 s  |     30.0 | 12.8 VRAM + 38.5 RAM                                       |

</details>
<details>
<summary>

<strong>Prefill rate by context depth</strong>

</summary>

Cold benchmark prefill throughput, measured in tokens per second.

| Pack                           |     8K |    16K |    32K |    64K |   128K |
|:-------------------------------|-------:|-------:|-------:|-------:|-------:|
| Qwen4-35B-A3B Official         | 10,723 | 11,147 | 10,936 | 10,534 | 10,233 |
| Qwen4-35B-A3B Unbound v1.2     | 10,778 | 11,088 | 10,933 | 10,527 | 10,232 |
| Inkling 2 Mini                 |  4,001 |  4,181 |  4,147 |  3,884 |  3,421 |
| Qwen3.8-Flash-Next UD-IQ3_XXS  |  2,955 |  3,831 |  4,174 |  4,449 |  3,895 |
| Swift Qwen3.8-Flash-Next IQ3_S |  2,376 |  3,439 |  3,905 |  4,346 |  3,939 |
| Gemma 4 26B A4B                |  1,932 |  1,901 |  1,830 |  1,705 |  1,503 |

</details>
<details>
<summary>

<strong>Served read throughput and time to first token</strong>

</summary>

Each prompt was sent as one request per size, with `cached=0`
throughout. Values are throughput (tok/s), followed by TTFT.

| Pack                       | 8K             | 32K            | 128K            | 256K           |
|:---------------------------|:---------------|:---------------|:----------------|:---------------|
| Qwen4-35B-A3B Official     | 10,574 (0.7 s) | 11,357 (2.9 s) | 10,404 (13.7 s) | 9,906 (25.8 s) |
| Qwen4-35B-A3B Unbound v1.2 | 7,853 (1.0 s)  | 11,383 (2.9 s) | 10,428 (13.6 s) | 9,896 (25.8 s) |
| Inkling 2 Mini             | 3,214 (2.6 s)  | 4,193 (8.6 s)  | 3,405 (44.2 s)  | 3,233 (77.0 s) |
| Gemma 4 26B A4B            | 1,804 (4.4 s)  | 1,807 (18.8 s) | 1,448 (20.9 s)  | 1,218 (28.5 s) |
| Qwen3.8-Flash-Next UD      | 2,202 (3.4 s)  | 3,828 (8.6 s)  | 4,066 (29.4 s)  | Capped at 128K |
| Swift Qwen3.8-Flash-Next   | 2,296 (3.3 s)  | 3,825 (8.6 s)  | 4,213 (28.4 s)  | Capped at 128K |

Prompt sizes actually read:

- **8K:** 7,501–8,453 tokens.
- **32K:** 32,783–36,049 tokens.
- **128K:** 119,536–150,507 tokens.
- **256K:** 248,987–255,584 tokens.

</details>
<details>
<summary>

<strong>Warm-context decode by context depth</strong>

</summary>

Conversational decoding in tokens per second. Each measurement is a
follow-up turn in the same conversation, reusing the existing KV
context.

| Pack                       |    8K |   32K |  128K |           256K | 256K vs 8K |
|:---------------------------|------:|------:|------:|---------------:|-----------:|
| Qwen4-35B-A3B Official     | 214.6 | 195.4 | 182.0 |          152.0 |        71% |
| Qwen4-35B-A3B Unbound v1.2 | 197.9 | 191.3 | 167.1 |          154.8 |        78% |
| Inkling 2 Mini             | 121.3 | 107.8 |  87.2 |           42.5 |        35% |
| Gemma 4 26B A4B            | 139.5 | 122.2 |  59.0 |           47.6 |        34% |
| Qwen3.8-Flash-Next UD      | 106.6 |  82.0 |  47.4 | Capped at 128K |          — |
| Swift Qwen3.8-Flash-Next   |  83.6 |  73.4 |  32.9 | Capped at 128K |          — |

</details>

## Model packs and sources

Model packs are maintained by their respective authors and communities.
Refer to each source for pack availability and licensing.

| Model                 | Available pack(s)                                                             | Source                                                                               |
|:----------------------|:------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
| Qwen4-35B-A3B         | `Qwen4-35B-A3B-NVFP4`, `Qwen4-35B-A3B-MXFP8`                                  | [Hugging Face](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40)        |
| Qwen4-35B-A3B Unbound | `Qwen4-35B-A3B-Unbound-NVFP4` (v1.4), PLE Q8_0 packs                          | [Hugging Face](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Unbound-Basalt-RTX40) |
| Qwen3.8-Flash-Next    | `Qwen3.8-FN-NVFP4-DQ6_K`, `Qwen3.8-FN-UD-IQ3_XXS`                             | [Hugging Face](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40) |
| DeepSeek-V4.1-Flash   | `DeepSeek-V4.1-Flash-1017-UD-IQ1_M`                                           | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt)        |
| Qwen3.8-27B           | `Qwen3.8-27B-QUASAR-NVFP4`                                                    | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt)                     |
| Qwen3.6-35B-A3B       | `Qwen3.6-35B-A3B-NVFP4`                                                       | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt)                 |
| Hy4-flash             | `Hy4-flash-NVFP4`                                                             | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt)                       |
| Inkling 2 Mini        | `Inkling-2-Mini-NVFP4-MX8`                                                    | [Hugging Face](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40)      |
| ERNIE-5.5-Flash       | `ERNIE-5.5-Flash-Preview-MXFP4`                                               | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| Gemma 4               | `Gemma-4-26B-A4B-it-NVFP4-F8`, `Gemma-4-31B-it-NVFP4-F8`, `Gemma-4-12B-it-F8` | [Hugging Face](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40)             |
| GLM-5.3-Flash         | `GLM5.3-Flash-UD-IQ1_S`, `GLM5.3-Flash-UD-IQ2_XXS`                            | Converted from Unsloth GGUFs                                                         |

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
