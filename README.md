# Basalt-RTX40

### Bring powerful local AI inference to NVIDIA RTX 40-Series GPUs.

**Basalt-RTX40** is an independent NVIDIA Ada Lovelace (`sm_89`) adaptation of [Basalt](https://github.com/jesdga95/basalt), bringing high-performance local LLM inference to GeForce RTX 40-Series desktop and laptop GPUs.

Run advanced AI models directly on your own hardware with optimized GPU execution, speculative decoding, efficient memory management, and OpenAI-compatible and Anthropic-compatible APIs.

<p align="center">
<a href='https://ko-fi.com/T3V62CB4CM' target='_blank'><img height='36' style='border:0px;height:36px;' src='https://storage.ko-fi.com/cdn/kofi3.png?v=6' border='0' alt='Buy Me a Coffee at ko-fi.com' /></a>
</p>

## Screenshots
<p align="center">
  <img src="docs/img/Qwen4_max-running1.png" alt="Qwen4 running a single AI agent" width="800" />
  <br />
  <sub><strong>Single-Agent Execution</strong> - Qwen4 running an individual AI agent. (Default = --max-running 1)</sub>
</p>
<p align="center">
  <img src="docs/img/Qwen4.gif" alt="Qwen4 running four AI agents in parallel" width="800" />
  <br />
  <sub><strong>Parallel Multi-Agent Execution</strong> - Qwen4 running four AI agents simultaneously. (--max-running 4)</sub>
</p>
<p align="center">
  <img src="docs/img/frontend-rtx40.png" alt="Basalt-RTX40 web interface" width="800" />
  <br />
  <sub><strong>Basalt-RTX40 Web Interface</strong> - on NVIDIA RTX 40-Series GPUs.</sub>
</p>

## Why Basalt-RTX40?

The original Basalt project targets NVIDIA Blackwell GPUs. This fork brings its inference engine and optimizations to NVIDIA Ada Lovelace, extending Basalt to the entire RTX 40-Series lineup.

- **Dedicated RTX 40-Series support** - Built specifically for Ada Lovelace GPUs (`sm_89`).
- **Current model packs** - Loads modern model packs, including the 0.7.0+ layout with `dense_i8` projections, an int8 head, and FP8 hyper-connections.
- **Seven KV cache formats** - `fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5` and `turbo3`, with `--kv-resident` streaming at long context (`k8v4` included since v0.3.7; resident `k8v4` shares batch windows; `k8v5` and `turbo3` stay on the card).
- **High-performance inference** - Optimized CUDA execution and speculative decoding for faster generation.
- **Beyond VRAM limitations** - Utilize GPU VRAM, system RAM, and supported storage-backed memory tiers to run models larger than available graphics memory.
- **Efficient MoE execution** - Optimized expert handling and memory management for Mixture-of-Experts models.
- **Long-context inference** - Support for large prompts and extended conversations.
- **Modern API compatibility** - OpenAI-compatible and Anthropic-compatible interfaces for existing AI applications.
- **Local and private** - Run inference on your own hardware without sending prompts to external AI inference services.

## Memory Management

Basalt uses a multi-tier memory architecture to extend model capacity beyond physical GPU memory.

| Memory Tier | Role |
|:--|:--|
| **GPU VRAM** | Provides fast access to GPU-resident model data and inference resources. |
| **System RAM** | Accommodates additional model data that cannot fit in GPU memory. |
| **NVMe SSD** | Provides an additional storage-backed tier for model data exceeding available RAM. |

This approach allows larger models to run across available hardware resources rather than requiring the entire model to fit in GPU VRAM.
Actual performance depends on memory bandwidth, PCIe transfer speeds, storage performance, model architecture, quantization, and context length.

## Performance

### Hardware and Software Configuration for Benchmark

- **GPU:** NVIDIA GeForce RTX 4080, 16 GB (16,376 MiB), driver 621.47, power limit 320 W.
- **CPU:** Intel Core i9-14900K.
- **RAM:** 64 GB DDR5.
- **Operating System:** Windows 11.
- **CUDA runtime:** 13.5.
- **CUDA toolkit:** 13.0.88 (per benchmark metadata).
- **Build under test:** `Basalt-RTX40-v0.3.6` - the fixed benchmark baseline; each release's notes carry its own A/B against it.
- **Source tag:** `e315f17f8`.
- **Executables:** `bin/basalt.exe` and `bin/basalt-bench.exe`.

### Performance Highlights

| Model | Size (GiB) | 32K Prefill | Conversational Decode | Maximum Tested Context |
|:--|--:|--:|--:|--:|
| Gemma 4 26B A4B | 17.16 | 1,831 tok/s | 204 tok/s | 256K |
| Inkling 2 Mini | 18.26 | 4,084 tok/s | 156 tok/s | 256K |
| **Qwen4-35B-A3B** Official | 32.02 | **10,996 tok/s** | **247 tok/s** | 256K |
| **Qwen4-35B-A3B** Unbound v1.2 | 32.02 | **10,980 tok/s** | **250 tok/s** | 256K |
| Qwen3.8 Flash Next UD-IQ3_XXS | 81.59 | 2,269 tok/s | 100 tok/s | 128K |
| Swift Qwen3.8 Flash Next IQ3_S | 81.74 | 3,862 tok/s | 77 tok/s | 128K |

*The conversational decode figures above come from the 32K benchmark fixtures. They are not the structured-generation peaks or the separate warm-context measurements in the detailed tables below.*

---

## 1. Benchmark

All numbers measured on the hardware described above, with the benchmark baseline `Basalt-RTX40-v0.3.6` (tag `e315f17f8`) and its `bin/basalt.exe` / `bin/basalt-bench.exe`. That baseline is fixed on purpose: release notes record each version's own A/B against it, so a change that moves a decode or prefill path is called out there rather than re-baselining this table.

| Setting | Value |
|:--|:--|
| Engine context | `--max-context 262144` (256K), `--max-running 1` |
| KV | Model default for served reads; the bench's own default (fp16) for bench rows |
| Drafting | Each model's own default (`--spec` not passed); the bench metadata records the window per model |
| Prefill | `basalt-bench --model PACK -p <depths> -t conv -r 1 -o json -- --max-context ... --max-running 1` |
| Served read | One `serve` per pack, a single request carrying a prompt, sized to approximately 0.93 × the target depth |
| Decode at depth | A follow-up turn in the same conversation (KV warm), `max_tokens 96` |
| Cache | Every served read reported `cached=0`; no row is a prompt-cache hit |
| Unload | Each run terminated and the card was verified back to 0 MiB before the next pack |

### Measurement Terminology

- **Cold Prefill:** Prompt processing measured using `basalt-bench`.
- **Served Read:** Prompt processing through the running Basalt server, with prompt caching disabled.
- **Warm-Context Decode:** Generation in a follow-up turn using the existing conversation KV state.
- **TTFT:** Time to First Token, measured from the engine's own `s1 done` log line.
- **Conversational / Structured / Prose:** The three generation fixtures reported by the benchmark.

## 2. Single-Point Model Matrix

| Pack | Size (GiB) | Quant / KV (bench) | Draft | Prefill 32K (tok/s) | Decode Conv. / Struct. / Prose (tok/s) | Read ~34K | Load (s) | Memory Placement |
|:--|--:|:--|--:|--:|:--|:--|--:|:--|
| `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` | 17.16 | NVFP4 / fp16 | spec 7 | 1,831 ± 1.6 | 204 / 317 / 171 | 34,381 tok @ 1,787 tok/s, TTFT 19.4 s | 9.0 | 9.4 VRAM + 6.6 RAM |
| `Inkling-2-Mini.basalt` | 18.26 | NVFP4 / fp16 | spec 16 | 4,084 ± 38.8 | 156 / 352 / 111 | 36,196 tok @ 4,399 tok/s, TTFT 8.4 s | 9.0 | 1.9 VRAM + 15.1 RAM |
| `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 | NVFP4 / fp16 | spec 8 | 10,996 ± 28.2 | 247 / 513 / 212 | 33,137 tok @ 10,659 tok/s, TTFT 3.2 s | 21.0 | 13.2 VRAM + 6.4 RAM + 10.7 n-gram; 256K KV 5.4 GiB elastic |
| `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 | NVFP4 / fp16 | spec 8 | 10,980 ± 46.0 | 250 / 511 / 198 | 33,137 tok @ 11,060 tok/s, TTFT 3.1 s | 18.0 | Same as above |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS.basalt` | 81.59 | IQ3_XXS / fp16 | spec 8 | 2,269 ± 54.7 | 100 / 175 / 99 | 33,230 tok @ 3,701 tok/s, TTFT 9.1 s | 30.0 | 12.8 VRAM + 38.9 RAM (51.7 of 81.6) |
| `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.basalt` | 81.74 | Swift / fp16 | spec 8 | 3,862 ± 154.3 | 77 / 158 / 78 | 33,166 tok @ 3,679 tok/s, TTFT 9.1 s | 30.0 | 12.8 VRAM + 38.5 RAM (51.3 of 81.7) |

32K prefill, approximately 34K served read, and decoding on the benchmark fixtures.

## 3. Prefill Rate by Depth

| Pack | 8K | 16K | 32K | 64K | 128K |
|:--|--:|--:|--:|--:|--:|
| **Qwen4-35B-A3B** Official | 10,723 | 11,147 | 10,936 | 10,534 | 10,233 |
| **Qwen4-35B-A3B** Unbound v1.2 | 10,778 | 11,088 | 10,933 | 10,527 | 10,232 |
| Inkling 2 Mini (bench ctx 252,928) | 4,001 | 4,181 | 4,147 | 3,884 | 3,421 |
| Qwen3.8-Flash-Next UD-IQ3_XXS | 2,955 | 3,831 | 4,174 | 4,449 | 3,895 |
| Swift Qwen3.8-Flash-Next IQ3_S | 2,376 | 3,439 | 3,905 | 4,346 | 3,939 |
| Gemma 4 26B A4B | 1,932 | 1,901 | 1,830 | 1,705 | 1,503 |

Cold benchmark prefill throughput, measured in tokens per second.
One benchmark call per pack with `-p 8192,16384,32768,65536,131072`, `-t conv`, and `-r 1`.

## 4. Served Read: Throughput and Time to First Token

| Pack | 8K | 32K | 128K | 256K |
|:--|:--|:--|:--|:--|
| **Qwen4-35B-A3B** Official | 10,574 (0.7 s) | 11,357 (2.9 s) | 10,404 (13.7 s) | 9,906 (25.8 s) |
| **Qwen4-35B-A3B** Unbound v1.2 | 7,853 (1.0 s) | 11,383 (2.9 s) | 10,428 (13.6 s) | 9,896 (25.8 s) |
| Inkling 2 Mini | 3,214 (2.6 s) | 4,193 (8.6 s) | 3,405 (44.2 s) | 3,233 (77.0 s) |
| Gemma 4 26B A4B | 1,804 (4.4 s) | 1,807 (18.8 s) | 1,448 (20.9 s) | 1,218 (28.5 s) |
| Qwen3.8-Flash-Next UD | 2,202 (3.4 s) | 3,828 (8.6 s) | 4,066 (29.4 s) | Capped at 128K |
| Swift Qwen3.8-Flash-Next | 2,296 (3.3 s) | 3,825 (8.6 s) | 4,213 (28.4 s) | Capped at 128K |

Each prompt was sent as one request per size, with `cached=0` throughout.

Prompt sizes actually read:
- **8K:** 7,501–8,453 tokens.
- **32K:** 32,783–36,049 tokens.
- **128K:** 119,536–150,507 tokens.
- **256K:** 248,987–255,584 tokens.

## 5. Decode Performance by Context Depth

| Pack | 8K | 32K | 128K | 256K | 256K vs 8K |
|:--|--:|--:|--:|--:|--:|
| **Qwen4-35B-A3B** Official | 214.6 | 195.4 | 182.0 | 152.0 | 71% |
| **Qwen4-35B-A3B** Unbound v1.2 | 197.9 | 191.3 | 167.1 | 154.8 | 78% |
| Inkling 2 Mini | 121.3 | 107.8 | 87.2 | 42.5 | 35% |
| Gemma 4 26B A4B | 139.5 | 122.2 | 59.0 | 47.6 | 34% |
| Qwen3.8-Flash-Next UD | 106.6 | 82.0 | 47.4 | Capped at 128K | - |
| Swift Qwen3.8-Flash-Next | 83.6 | 73.4 | 32.9 | Capped at 128K | - |

Warm-context conversational decoding, measured in tokens per second.
Each measurement is a follow-up turn in the same conversation, so the existing KV context is reused for generation.

>These results are measurements from one specific hardware and software configuration. They are not guaranteed performance figures for every RTX 40-Series GPU.

## 6. Model Packs and Sources

| Pack | Source |
|:--|:--|
| Qwen4-35B-A3B Unbound v1.2 | [nokeepai/Qwen4-35B-A3B-Unbound-Basalt](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt) |
| All other models | Local conversion of base model |

---

## Supported GPUs

Basalt-RTX40 targets NVIDIA Ada Lovelace (`sm_89`) architecture.

### Desktop GPUs

- GeForce RTX 4090
- GeForce RTX 4080 SUPER
- GeForce RTX 4080
- GeForce RTX 4070 Ti SUPER
- GeForce RTX 4070 Ti
- GeForce RTX 4070 SUPER
- GeForce RTX 4070
- GeForce RTX 4060 Ti
- GeForce RTX 4060

### Laptop GPUs

- GeForce RTX 4090 Laptop GPU
- GeForce RTX 4080 Laptop GPU
- GeForce RTX 4070 Laptop GPU
- GeForce RTX 4060 Laptop GPU
- GeForce RTX 4050 Laptop GPU

All listed RTX 40-Series GPUs are supported by this fork.

> **Important:** This project targets NVIDIA RTX 40-Series GPUs. RTX 50-Series / Blackwell users should use the [original Basalt project](https://github.com/jesdga95/basalt).

## Supported Models

Basalt supports multiple model architectures, including:
- Qwen4-35B-A3B
- Qwen3.8-27B
- Qwen3.8-Flash-Next
- Qwen3.6-35B-A3B
- Inkling 2 Mini
- Gemma 4
- DeepSeek-V4.1-Flash
- Hy4-flash
- GLM-5.3-Flash
- ERNIE-5.5-Flash

Not every model or quantization is supported in every configuration. Actual model capacity depends on available GPU memory, system RAM, storage, and context length.
For model-specific information, see the [Models documentation](docs/models/index.md).

## Quick Start

Get Basalt-RTX40 running on your machine in a few steps.

### 1. Download

Download the [latest release](https://github.com/FahadAlAlawi/basalt-RTX40/releases/latest) for Windows x64, Linux x64, or Linux ARM64.
Extract the downloaded archive to your preferred location.

### 2. Download a Model

Choose a compatible model and download its supported model pack.
Make sure the model's quantization and memory requirements are suitable for your GPU and available system RAM.
Community GSQ-RCO GGUFs convert with the bundled `tools/convert/convert.py` (Python 3.12+ and numpy; see [Model Files](docs/model-file.md)).

### 3. Configure

Open the configuration file and set the model path and inference options according to your hardware.
For configuration details and available options, see the [Configuration Guide](docs/configuration/index.md).

### 4. Start Basalt

Launch the server using the included startup script or the documented command for your platform.
Once the server starts, it will expose its API endpoint locally.

### 5. Connect and Chat

Open the local web interface in your browser and start chatting.
You can also connect external applications using the OpenAI-compatible or Anthropic-compatible API.

**Need help?** See the [Running Basalt Guide](docs/running.md) for detailed instructions.

## Requirements

- NVIDIA GeForce RTX 40-Series GPU.
- Compatible NVIDIA graphics driver.
- CUDA Toolkit 13, for the `cublas64_13.dll` and `cublasLt64_13.dll` runtime. The archive ships no CUDA libraries, so a driver-only installation is not enough.
- Windows x64 or a supported Linux environment.
- Python 3.12 or newer for the local server.
- Sufficient system RAM and storage for your selected model.

**[Download NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)**

Actual model capacity and performance depend on available GPU memory, system RAM, storage performance, quantization, and context length.

## Documentation

- [Running Basalt](docs/running.md)
- [Configuration](docs/configuration/index.md)
- [Supported Platforms](docs/platforms.md)
- [Models](docs/models/index.md)
- [Example Configurations](docs/configuration/examples.md)
- [Building from Source](docs/building.md)

## Based on Basalt

Basalt-RTX40 is an independent fork of [Basalt](https://github.com/jesdga95/basalt), adapted and maintained to bring its inference capabilities to NVIDIA RTX 40-Series GPUs.

Special thanks to the original Basalt contributors and the projects that make this work possible:

- [Basalt](https://github.com/jesdga95/basalt)
- [Strata](https://github.com/Niko1221/Strata)
- [Infernix](https://github.com/Wallawalla47/Infernix)
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)
- [NInfer](https://github.com/Neroued/ninfer)

## License

MIT License. See [LICENSE](LICENSE) for details.
