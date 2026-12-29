# Qwen3.8-27B

A dense model. Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md). Rounding and quality: [precision](../precision/qwen38-27b.md).

## Pack

One file from QUASAR's quantization-aware NVFP4 checkpoint
([QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4), Apache-2.0), with the
DFlash 2 block drafter ([z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)):

- GDN, attention and MLP projections: QUASAR's NVFP4 codes and scales, moved bit for bit with their tensor scales.
- GDN a and b projections (48 rows each): QUASAR's NVFP4 values rounded once to BF16.
- Output head: QUASAR's BF16 head as FP8 rows (E4M3 codes, an FP32 scale per row), rounded once by the converter.
- The MTP layer and the block drafter: BF16 projections as Q8_0; at load the block drafter's projections are rounded to
  NVFP4 (drafts only: the target model checks every draft). Vision: the BF16 tower, as stored.
- The BF16 token embedding stays in page-locked RAM (2.4 GiB); everything else sits on the main card (16.0 GiB with
  the block drafter, 14.0 GiB without a drafter).

Download it from [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) (`hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models`),
or build the same file yourself: [model file](../model-file/qwen38-27b.md). NVIDIA's NVFP4 checkpoint converts with the
same command; how each compares against BF16: [precision](../precision/qwen38-27b.md#quality-against-bf16).

## Architecture

The `qwen35` architecture (Qwen3.5, 3.6 and 3.8 dense): 64 layers, 3 gated delta-net layers to 1 gated attention layer, a dense
SwiGLU FFN in each, interleaved M-RoPE for pictures. It runs on Basalt's shared dense stack (`src/dense`), which reads every
width from the pack; the GDN and attention kernels are shared with Flash-Next.

## Memory

- **Context:** `--max-context`, default 8,192, up to the model's 262,144; past it with `--rope-scaling yarn --rope-scale F`
  (up to 262,144 x F; [configuration](../configuration/index.md#context-and-kv-cache)), which also changes short prompts'
  output, so leave it off below 262,144 ([precision](../precision/qwen38-27b.md#context-past-262144)).
  `--kv fp16` (default) takes 64 KiB per position over the 16 attention layers, `--kv int8` 33 KiB (int8 codes with an fp16
  scale per 64 values), `--kv nvfp4` 18 KiB (E2M1 codes with an E4M3 scale per 16 values, keys turned by a Hadamard
  transform) and the experimental `--kv k8v5` 29 KiB (Q8_0 K and Q5_1 V, both turned by the Hadamard transform;
  [precision](../precision/qwen38-27b.md)). On a 32 GB card one slot holds about 190K positions in fp16 and the
  full 262,144 in int8. `--kv nvfp4` adds one int8 copy of a layer's positions that prompt chunks read (2 KiB per position
  of `--max-context`). Both `gpu-mode`s accept `--kv nvfp4`: in `split` each card holds its layers' cells, and in `peer` the
  stage hands a chunk's cells back whole (1,152 B each). `--kv k8v5` is checked on one card only (its rotated blocks are not
  part of the prompt split's copies), so a second card is refused in either mode with the reason, and neither format runs
  with `--kv-resident`.
- On one card or with a peer, the default **elastic KV pool** maps pages as conversations grow. A split allocates each
  slot's KV at startup. The engine sizes the pool after allocating the prompt workspace, keeping `--vram-reserve-mib`
  and a separate 1,024 MiB (1,536 MiB with vision enabled) outside the pool for later allocations. If the pool budget
  cannot hold one conversation at the requested context, startup reports the required and available amounts.
  The "free with everything loaded" line reads the device again and may include capacity the pool will back later.
- **K/V streaming:** `--kv-resident N` (default 0, off) keeps each attention layer's first N positions on the card and the
  rest in page-locked RAM, so a context or slots whose cache does not fit the card still starts. Attention reads every
  position for every token, so each decoded token reads all positions past N over the bus: decode slows with every position
  in RAM. A prompt chunk copies each layer's positions in RAM to the card once (one layer's worth of VRAM, kept for the run)
  while the layers before it run, so prompt reads stay close. The output is bitwise the same as with every position on the
  card. With `--kv-resident` below the context the second card does not read prompts ([below](#peer-long-prompts-on-a-second-card)).
  On a 32 GB card on a PCIe 5.0 x8 link (28.8 GB/s measured host to card), `--kv int8`, a 250,038-token prompt
  (repeating text, which drafts well), 64 to 256 tokens decoded:
  | Positions in RAM | Prompt read | Decode, `--spec 0` | Decode, drafted |
  | --- | --- | --- | --- |
  | none (`--kv-resident 0`) | 4,345 tok/s | 45.4 tok/s | 79.0 tok/s |
  | 32K | 4,251 tok/s | 14.6 tok/s | |
  | 64K | 4,212 tok/s | 8.6 tok/s | 15.7 tok/s |
  | 128K | 4,183 tok/s | 4.7 tok/s | 8.4 tok/s |
  | 200K | 4,171 tok/s | 3.1 tok/s | |

## Drafting

On by default with the published DFlash 2 pack's drafter; `--spec N` caps the window (default 16, at most 16), `--spec 0` turns it off. The block
drafter runs its block of 8 rows, and a wider block (up to the window) after windows whose drafts were all taken, and offers
every draft of the block; the draft policy reads each draft's confidence to pick the window. Without it the MTP layer drafts one
token per step. `--suffix-draft N` (default 3, `0` = off)
also fills a window from an earlier repeat of at least N tokens in the context, where the draft policy expects it to pay.
Output is exactly plain decoding's: a row's arithmetic does not depend on the window's rows, drafted or not, alone or batched.
A sampled request without a `seed` draws the block drafter's drafts and keeps them by speculative sampling: its tokens follow the
model's distribution exactly, and more drafts are kept than the drafter's best guesses would give
([precision](../precision/qwen38-27b.md#sampling-with-drafts)).

The optional [UBTree drafter](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree) converts with the same `--drafter`
option ([conversion](../model-file/qwen38-27b.md#ubtree-drafter)). Its trained block has 16 positions and 64 candidates
per depth. The selector builds a tree of 16 verification nodes by default; `--spec` caps that budget, up to 32.
A tree consisting of one chain uses the ordinary causal verifier; branches use ancestor-masked attention and recurrent
state updates. Sampled requests use causal chains; narrow lists without a seed use rejection sampling.
The draft backbone batches across slots; pending trees verify individually. Tree arithmetic can change rounding and
greedy output ([precision](../precision/qwen38-27b.md#ubtree-verification)).

| Fixture | DFlash 2 | UBTree |
| --- | ---: | ---: |
| Conversation | 299 ± 22 | 311 ± 7 |
| Structured | 809 ± 7 | 810 ± 11 |
| Prose | 216 ± 3 | 226 ± 9 |

Structured throughput is tied within the observed spread. A small reasoning spot check, the first four
`HuggingFaceH4/MATH-500` test problems (revision `6e4ed1a2`), thinking enabled, greedy, stop at EOS, cap 8,192,
gave pooled decode throughput of 475 versus 433 tok/s in ABBA runs. Both packs gave the expected four final answers;
generated lengths differed. This spot check is not a full MATH-500 evaluation.

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)): `"gpu": "0,1", "gpu-mode": "peer"` or
`"gpu": "0,1,2", "gpu-mode": "split"`. Peer runs on two cards and refuses a third. Split runs on two to eight cards. The model refuses
`tensor`. With `gpu` unset and several cards visible, the model runs on GPU 0 and the start
warns once.

| Mode | What the second card does | When to use it |
| --- | --- | --- |
| `peer` | reads the last layers of long prompts as a pipeline beside the main card; decode stays on the main card | the model, the context and the slots fit the main card |
| `split` | holds the later layers with their KV cache and recurrent state and runs them in every window and prompt chunk | they do not fit the main card |

Both give the same tokens as one card (greedy, checked at 65,536 context on conversation, struct, prose and a 16,672-token prompt).
With `--kv nvfp4` both modes matched one card at 32,768 context on the same four fixtures.
`--kv-resident` below the context refuses `peer`. A receiving card needs workspace for a full 4,096-row chunk.
If it runs short, reduce its share with `--gpu-share`.

## Peer: long prompts on a second card

The line works with everything a read on the main card does: the KV pool's slots (a slot's read runs while the others wait: the line
reads a whole prompt across the cards, not the canonical grid's chunks beside windows), pictures and video (a picture's rows go through the main card; the text before and after reads across the cards), the conversation cache and
its checkpoints, the thinking budget. A cancelled request is met within two chunks on either card (0.9 s into a 16K read and 1.4 s into a 40K one, against 0.5 and 0.8 s on one card)
and the next request finds the state it would find after a cancel on one card.

## Split: later layers when they do not fit one card

With `gpu-mode split` the layers are cut by the shares (by default the cards' free VRAM): the main card keeps layers 0 to N-1 with the
head, the drafter and the image encoder, and each later card holds the next band of layers with their own KV
cache and recurrent state for every slot. On two cards the start line names the parts, then `layer split: layers 0-N-1 (... GiB) on CUDA0, N-63 (... GiB) on CUDA1`.
Three or more cards (up to eight) each hold one band; the residual is handed from one card to the next, and a prompt's chunks run as a pipeline across them.

- **The cut** divides every byte by the cards' free VRAM: each layer's weights, cells and state, and what a card holds whatever
  its layers (the head and the drafter on the main card). A cut that fits is the one two cards already used. When it does not
  fit, layers move onto a card that has room. `gpu-share` and `--diag-gpu-cut` stay as given and are not moved. A part that
  still does not fit is refused with its numbers (lower that card's `gpu-share`, `--max-context` or `--max-running`). Nothing is
  priced: a model that fits one card splits only when you say so.
- **A conversation on disk** belongs to the cut that saved it when a drafter is on: under another one its drafter state would lie
  between other layers' GDN state, so it is not used there and the prompt is read again.
- **Decode:** each card runs its layers of every window as its own CUDA graph; the residual crosses through page-locked RAM that both
  graphs read and write with kernels, and the main card reads the block drafter's rows of the later layers back. Every product on the
  second card is planned as on the main card, so the output is the main card's alone to the bit, at every window width, with
  several slots, checkpoints and parked conversations.
- **Prompts:** chunks run as a pipeline, the second card reading a chunk's later layers while the main card reads the next chunk's
  first layers. With the MTP drafter (no block drafter in the pack) a prompt runs chunk by chunk.
- **`--kv-resident`** applies on both cards: each keeps the first N positions of its attention layers in VRAM.

## Images and video

`--vision dynamic`: the encoder's weights wait in page-locked RAM and go to the card for each request's pictures. Video works as
for Flash-Next ([video](../running.md#video)); frames decode on the CPU.

## Limits

- `--kv-resident` keeps the MTP drafter's own cache on the card (the block drafter's is a short window).
- Slots whose windows fit 16 rows together (every slot in plain decoding, two slots of 8-row drafted windows) share one pass through the weights each round, and their block drafters run two blocks a pass; a window that does not fit takes a pass of its own. Prompt reads run per slot.
- **Idle sleep** (`--idle-sleep`) has no cache to give back first: the driver moves all the GPU state, both cards' on two cards (peer or split), to RAM (one card: 3.8 s down, 1.7 s back; the split: 7.7 s and 3.6 s). The next greedy reply is the same as before the sleep.
- A second card either reads long prompts (`peer`) or runs the later layers (`split`), never both; no second-card drafting.

## Speed
