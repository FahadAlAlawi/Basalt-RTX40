# Inkling 2 Mini

Thinking Machines Lab's Inkling 2 Mini (Apache-2.0). Runs with the same command as any model: `basalt serve PACK`. What it
supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/inkling2.md).

## Pack

The default download is `Inkling-2-Mini-NVFP4-MX8.basalt` (19.6 GB, SHA-256
`28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99`), built from the official release with its vision encoder
and DSpark drafter:

- Routed experts, layers 0 to 19: the release's NVFP4 codes and scales, bit for bit (14.7 GiB for all 24 layers).
- Routed experts, layers 20 to 23: the release's MXFP8 codes and UE8M0 scales, bit for bit (`GGML_TYPE_MXFP8 = 46`).
- Attention, gate, short-convolution and output projections: Q8_0 of the BF16 values.
- Output head: BF16 in the file; the engine rounds it to Q8_0 as it loads. Token embedding BF16. Norms, router, biases and the
  loop's small tensors F32; loop controllers BF16.
- Vision encoder and projector (BF16, 0.6 GB) and the DSpark drafter (BF16, 0.6 GB), whole.

`Inkling-2-Mini-NVFP4-DQ8.basalt` (19.7 GB) stores layers 20 to 23 as Q8_0 of the release's MXFP8 values,
everything else as above. The MX8 pack reads a prompt about 5% faster on the card, with the release's native bits on
block-scaled MXFP8 tensor cores, at level quality ([precision](../precision/inkling2.md#against-the-reference)). Either loads.

Build it from the release directory: `tools/convert/convert.py --checkpoint DIR` reads both safetensors files, the quant config,
the tokenizer and the template, and writes the MX8 form.

The released pack supplies a sampling temperature of `1.0`. Without an override, `top_p=1.0` and `top_k=0` leave both tail
filters off. If a sampled reply loses coherence after adding a repetition penalty, repeat the same request and seed with
`repetition_penalty=1.0`. To keep the penalty, try either `top_p=0.95` or `top_k=40`.
See [sampling defaults](../configuration/sampling.md#the-model-files-defaults).

## Architecture

The `inkling2` architecture (code in `src/models/inkling2`): 24 physical layers, 2,304 wide, no rotary positions anywhere in
the text model.

- **Loop:** a prelude (layers 0 to 5), a core (6 to 17) run three times, and a coda (18 to 23): 48 layer visits a token, each
  with its own cache and short-convolution state. Passes 2 and 3 start again from the prelude's output and mix in messages from
  the pass before through learned controllers.
- **Attention residuals:** a layer's input is a softmax mix over the finished blocks of 6 layers and the current one, not a
  plain residual stream.
- **Attention:** 24 query heads, 8 key/value heads of 128. Layers 5, 11, 17 and 23 attend every position (8 visits a token);
  the other 20 attend a window of 1,024. Keys and values pass a causal short convolution; a learned relative bias over the last
  1,024 positions, a sink per head and an output gate.
- **MoE:** 128 routed experts per layer, top 8 by sigmoid, 1,152 wide, with a softcapped SwiGLU; no shared expert.
- **Vision:** a 23-layer ViT reads a picture at its own size, padded to multiples of 40 pixels; one token per 40 x 40 cell.

## Memory

All experts spilled from the main card need page-locked physical RAM at load.
There is no file-backed fallback for that allocation. The GPU plan checks the
spill against available RAM when known. CUDA may still refuse a smaller allocation
because the driver limits pinned pages. Increasing a page file adds commit capacity
but does not increase physical RAM. Freeing VRAM can reduce the spill.

## Two cards

`gpu` names two cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)): `"gpu": "0,1", "gpu-mode": "peer"` or
`"split"`. The model runs both on two cards and refuses `tensor` and a third card. With `gpu` unset and two cards visible the start warns once that GPU 1 is unused.
At default settings one card is the fastest setup up to 1M tokens of context: the experts that do not fit are computed on the CPU
and the elastic copies bring them back while the caches leave room, so most runs need neither mode. Use a mode when a card is too
small or held back (a desktop, another process).

    | | 1,572 spilled (`--expert-cache 1500`) | 672 spilled (`--expert-cache 2400`) |
    | --- | --- | --- |
    | Prompt read, 16K | 6,234 against 7,445 tok/s | 9,855 against 10,393 |
    | Prompt read, 64K | 5,670 against 6,560 | 8,514 against 8,488 |
    | Conversation | 116.5 against 290.5 | 244 against 345.5 |
    | Struct | 112.5 against 404 | 246.5 against 597.5 |
    | Prose | 128.5 against 254.5 | 242 against 297.5 |

## Long prompts

## Drafting

On when the pack has the DSpark drafter. One block pass drafts up to seven tokens: three dense layers over the anchor and seven
mask rows, reading keys and values made from the target's visits 5, 23 and 41 and its final state, then a recurrent Markov
head over the target's head (screened through 2-bit copies of its rows). The draft policy picks each window by expected
tokens per millisecond (`include/basalt/spec/draft_policy.hpp`). `--spec N` caps the window (default 8: the last accepted token
plus the block); `--spec 1` turns it off. The target checks every draft: output is plain decoding's.
A window also takes a draft copied from an earlier repeat of at least 3 tokens of the context when the policy expects
more from it than from the block: a 2,405-token copy prompt decodes 13 % faster. The model takes no `--suffix-draft` flag, so the
threshold stays 3.

## Parallel slots

A served pack runs one request at a time unless `--max-running N` asks for up to 64 slots, on one card or two, each with its own
caches, rings and drafter context, its batch windows sized for N (16 rows a slot up to 320);
outside `gpu-mode split`, the slots whose own buffers and the batch's shared ones do not fit beside one conversation of the whole `--max-context`
(with every expert that must leave in RAM) are not made, and the start log says how many were;
the forward's scratch, the prompt path and the drafter's tap are one for all of them. A slot's rings come from the KV pool
while it holds a conversation, so idle slots leave the card to the expert copies. A slot alone drafts as the solo loop does
(prompt lookup beside the drafter, a long match taking the window, confident drafts continued from the conversation). The busy slots decode together, one pass through the weights of up to 8 rows
([batched decoding](../architecture/batching.md)), the rows going to the drafts likeliest kept. Their full visits' cells come
from the card's KV pool as each conversation grows, and a new request's prompt reads in 4,096-row chunks of the canonical
grid beside the other slots' windows ([continuous batching](../architecture/continuous.md)), staging its RAM experts from RAM.
A request alone in its slot gives the same greedy tokens as with one slot, and requests decoding together each give the
tokens they give alone while their decode finds every expert it routes to on the card; a conversation whose cache grow sends
copies a request routes to back to RAM ends that ([where invariance ends](../architecture/continuous.md#experts-in-ram)).

## Images

## Chat, thinking and tools

- **Template:** the release's Jinja template, with `<|message_*|>` roles and content blocks.
- **Thinking:** the template writes an effort level into a system message: `reasoning_effort` `none` (0), `minimal` (0.1),
  `low` (0.2), `medium` (0.7), `high` (0.9, the template's default), `xhigh` and `max` (0.99), or a number from 1 to 100 as
  hundredths (at most 0.99). There is no hard switch: at `none` the model still writes a short thinking block (a few hundred
  tokens), so leave room in `max_tokens`. As a practical floor, use 1,024 tokens for short answers and 2,048 when evaluating
  answer quality; a 512-token cap can end with `length` before the answer is complete. If that happens, raise `max_tokens` or
  set an explicit `reasoning_budget_tokens` / `answer-room` value; a reserved answer room helps but cannot guarantee a complete answer.
- **Structured output:** under a JSON schema or `json_object` the model thinks first, as its effort asks, and the grammar
  holds only the answer block; the answer cannot end before its value is whole. At `none` it answers at once.
- **Tools:** the model writes `<|content_invoke_tool_json|>{"name": ..., "args": {...}}`; several calls per turn are supported.
  The server also reads the forms the model drifts into: a call whose header has no name, or has no header at all (the name
  is in its JSON), a call written after a block it left open or cut off before its end, and a call written as XML
  (`<invoke name="..."><parameter name="...">...</parameter></invoke>`, bare or inside `<tool_call><function_calls>`, with
  or without `string="true"`, or the same parameters under `<functions.name>`) or as a JSON object holding the name and
  the arguments (`{"name": "...", "arguments" | "args": {...}}`, bare or inside `<tool_call>`) when it names one of the
  request's tools. Tags quoted in code, or naming no tool of the request, stay text. A call cut off by `max_tokens` is not a call (the finish is `length`), but the arguments it streamed
  are closed into valid JSON.

## Limits

## Speed

| | Inkling 2 Mini | llama.cpp, IQ4_NL GGUF | Qwen3.8-27B (Basalt) |
| --- | ---: | ---: | ---: |
| Decode: conversation | 347 tok/s | 94.5 | 261 |
| Decode: struct | 628 tok/s | 92.5 | 768 |
| Decode: prose | 296 tok/s | 94.5 | 192 |
| Prompt read | 15,820 tok/s (16K) | 3,093 (`llama-bench` pp512) | 10,757 (16K) |

Drafts accepted: conversation 68.0 %, struct 97.5 %, prose 50.7 %. llama.cpp (29b52d398, `-fa 1`, full offload, no drafting)
ran the same token ids through `llama-server` with the same lengths and temperatures; `llama-bench` tg128 reads 96.3 tok/s.
The struct fixture runs to its 8,192-token cap on both engines.
