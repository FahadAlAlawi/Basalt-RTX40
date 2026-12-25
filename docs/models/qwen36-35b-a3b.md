# Qwen3.6-35B-A3B

**Qwen3.6-35B-A3B is deprecated.** Default builds include its successor [Qwen4-35B-A3B](qwen4-35b-a3b.md).
To run an existing Qwen3.6-35B-A3B pack, [build from source](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`.
## Pack

One `.basalt` file (21.1 GiB) converted from the official BF16 checkpoint ([Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0), with routed experts rounded to 4-bit NVFP4 on the GPU and the MTP drafter included:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (`hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --local-dir models`).
- Build from a BF16 checkpoint: [model file](../model-file/qwen36-35b-a3b.md).

## Architecture

The `qwen35moe` architecture: 40 layers (30 gated delta-net, 10 gated attention), hidden size 2,048, 32 value heads, and 256 routed experts per layer (top-8 active) plus one shared expert. It shares the GDN, attention, tokenizer, chat dialect, and vision stack with `qwen35`, adding GPU-resident NVFP4 routed-expert FFN kernels for decode and prefill.

## Memory and cards

## Drafting

On by default with the pack's MTP drafter (`--spec` default 8; `--spec 0` turns it off). Draft steps run as CUDA graphs, and the draft head scores a reduced candidate vocabulary. Output is bitwise identical to plain decoding.

## Speed

| Test | tok/s | Draft acceptance | Tokens per draft |
| --- | ---: | ---: | ---: |
| Prompt read, 16K tokens | 25,517 | | |
| Decode, conversation | 544 | 68.3% | 2.14 |
| Decode, structured output | 1,005 | 98.3% | 6.41 |
| Decode, prose | 503 | 62.3% | 1.94 |
