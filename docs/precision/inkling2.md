# Inkling 2 Mini precision

Where Inkling 2 Mini rounds and how its output compares. Guide: [Inkling 2 Mini](../models/inkling2.md).
Method: the [quality suite](quality-suite.md) (preferred). The KLD, PPL and top-1 figures on this page were measured with [wikitext KLD](quality.md#wikitext-kld).

## Summary

- **Against the reference:** the default pack (`NVFP4-MX8`, the release's MXFP8 experts native) scores mean KLD 0.00297 and top-1 97.83% over 100 chunks, and 0.00303 and 97.72% with its RAM experts on the CPU; the `NVFP4-DQ8` pack 0.00305 and 97.76% ([below](#against-the-reference)).
- **INT8 KV:** on the DQ8 pack, the 100-chunk run scored mean KLD 0.00343 with 97.47% top-1; its row is 144 bytes versus 256 for FP16.
- **NVFP4 KV (`--kv nvfp4`):** on the MX8 pack (100 chunks, pinned 900 GPU experts), `--kv nvfp4` scores mean KLD 0.00673 and 96.30% top-1 (PPL 7.0823) against `--kv fp8`'s 0.00452 and 97.20% (PPL 7.0688) on the same placement; its full-attention row is 80 bytes (10 KiB/position across the 8 full visits, −37.5% vs FP8 and −68.8% vs FP16), while the 40 fixed sliding-window rings stay FP8 (84.5 MiB total).
- **At 256k context:** FP8 saves 4.25 GiB and INT8 saves 3.74 GiB of total VRAM versus FP16 with the same expert placement ([measurements](#vram-use-at-256k-context)).
- **The reference is not a true BF16 model.** No BF16 checkpoint exists: the release ships its routed experts in NVFP4 and
  MXFP8. The base is the official release with its experts dequantized to BF16, so its KLD is not comparable with the other
  models' true-BF16 KLDs.
- **The experts are the release's bits.** Layers 0 to 19 keep the release's NVFP4 codes and scales as they are; layers 20 to 23 keep the release's MXFP8 codes and UE8M0 scales bit for bit in the MX8 pack, and as Q8_0 of those values in the DQ8 pack.
- **[Drafting](#drafting).** The target verifies every draft. Greedy tokens can differ across starts if the drafter changes which experts fit on the card.

## Weights

The pack, from the official release ([guide](../models/inkling2.md#pack)). Every rounding is deterministic and runs once in the
converter.

| Tensors | Stored as | From the release |
| --- | --- | --- |
| Routed experts, layers 0 to 19 | NVFP4 (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | bit for bit; the FP32 scale is the release's amax over its denominator, rounded once |
| Routed experts, layers 20 to 23 | MX8 pack: MXFP8 (E4M3, a UE8M0 scale per 32 values, type 46). DQ8 pack: Q8_0 | MX8: bit for bit. DQ8: the release's values rounded to Q8_0 by ggml's reference rounding (0.54% RMS error) |
| Attention, gate, short-convolution and output projections | Q8_0 | ggml's reference rounding of the BF16 values |
| Output head | BF16 | as stored; the engine rounds it to Q8_0 as it loads |
| Token embedding | BF16, in page-locked RAM | as stored |
| Norms, attention-residual queries, router, biases, convolution taps, relative tables, clip scales | F32 | as stored |
| Loop controllers | BF16 | as stored |
| Vision encoder and projector | BF16 | as stored |
| DSpark drafter | BF16 in the file; projections rounded to Q8_0 as they load; its full layer's K/V fp16 with `--kv fp16`, int8 with `--kv int8`, `fp8` and `nvfp4` (the target's int8 quantization rule, its own dense layout), its window layers' rings fp16 | drafting only; the target verifies every token. Its cache size feeds the expert placement ([Drafting](#drafting)) |

The release marks NVFP4 activation quantization as required (its own serving runs W4A4); transformers and llama.cpp run
dequantized weights, and so does the reference.

Formats measured for layers 20 to 23 over 20 chunks: native MXFP8 0.00265 KLD, Q8_0 of the MXFP8 values 0.00256 KLD, NVFP4 0.00431. Quantizing `w.proj`/`w.out` to MXFP8 raised 20-chunk KLD to 0.00421 (97.16% top-1, 4.9x weight L2 error vs Q8_0), so `w.proj`/`w.out` remain Q8_0. Keeping attention in BF16 instead of Q8_0 scored 0.00218 for 1.2 GB more reads a token; it was not taken.

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Routed experts | NVFP4, MXFP8 (Q8_0 in the DQ8 pack) | decode: q8_1 activations, fp32 sums (MXFP8 decoded to fp32 per block, matching CPU AVX2/AVX-512); experts in RAM on the CPU: Q8_0 activations, fp32 sums (MXFP8 codes decoded to fp32 by F16C, a weight block once for all the tokens of a window, every token's dot the same bits as the table-lookup scalar row on AVX2 and AVX-512), the card's softcapped SwiGLU; prompt chunks: NVFP4 layers on FP4 block-scaled tensor cores (two FP4 terms per activation row, fp16 SwiGLU/down intermediates), MXFP8 layers on block-scaled MXFP8 tensor cores (E4M3 activations + UE8M0 scales, fp32 accumulation, fp16 SwiGLU intermediate); Q8_0 layers via MMQ |
| Q8_0 projections (`w.proj`, `w.out`), head | Q8_0 (loaded into `q8_planes` for `w.proj`/`w.out`) | q8_1 activations via `native_q8_planes_mmvq` (decode, bitwise `native_q8_0_mmvq`); block-32 Q8_0 2-CTA TMA int8 tensor cores (`prefill::q8`, prompt); fp32 logits, softcap 30 |
| Router | F32 | fp32 sigmoid, top 8 |
| Attention-residual mixes, controllers, norms | F32, BF16 weights | fp32 |
| Attention caches | fp16, int8 (`--kv int8`: signed codes with an FP16 scale per 64 channels), fp8 (E4M3, unit scale), or nvfp4 (`--kv nvfp4`: E2M1 codes with an E4M3 scale per 16 channels and 128-point Hadamard rotation on K/Q for the 8 full visits; fixed sliding-window rings in FP8) | decode: fp32 scores and softmax (a full int8 cache at 32,768 keys and more, and full fp16/fp8/nvfp4 caches: fp16 tensor-core tiles, [below](#attention-caches)); prompt: values dequantized to fp16 tiles, fp32 accumulation |
| Short-convolution state | fp32 | fp32 |

A decode row's arithmetic does not depend on how many rows share its window. Prompt chunks round differently from decoded rows;
a read of up to 16 tokens (64 with experts in RAM) runs as decode windows and rounds as decoded rows.

The prompt path's NVFP4 experts, measured over 20 chunks: one FP4 term per activation (the release's W4A4) 0.00407 KLD, two
terms 0.00264; the same chunks through MMQ (q8_1 activations) 0.00252. Two terms were taken: the prompt reads about 1.5 times
as fast as through MMQ.

## Attention caches

- **`--kv fp16` (default):** keys and values as fp16.
- **`--kv fp8`:** E4M3 codes with a unit scale. Keys are L2-clipped and values RMS-normed by construction, so they fit E4M3's
  range without a scale. A row uses 128 bytes.
- **`--kv int8`:** signed INT8 codes, with an FP16 scale for each 64-channel group: the scale is the group's largest
  magnitude over 127 rounded to fp16, a code the value over it rounded to nearest even and clamped to ±127. A row uses 144
  bytes (128 codes, 2 scales, 12 zero bytes), about 44% less than FP16's 256 bytes and 12.5% more than FP8. Decode scores
  keys in fp32 from code × scale (exact), values go to fp16 tiles rounded once from the same product. Decode rows of a
  full-attention cache at 32,768 keys and more read it on the tensor cores instead: the key codes are staged to fp16
  exactly and each 64-channel group's fp32 QK partial takes its scale after the accumulation; queries and the dequantized
  values round to fp16; the probabilities are scaled by 2^15 before they round to fp16 for the value product, and the fp32
  numerator drops that scale before the split merge, while the softmax denominator sums the unscaled fp32 probabilities. A
  row's arithmetic is the same alone and in a verify window at the same key count, but not bit-identical to the scalar
  reader, which shallower rows and the sliding-window layers keep.
- **`--kv nvfp4`:** E2M1 codes with an E4M3 scale per 16 channels on the 8 full-attention visits (80 bytes per head row: 64 code
  bytes, 8 scale bytes, 8 zero padding bytes; 10 KiB per position, 37.5% less than FP8 and 68.8% less than FP16). Keys and
  queries are turned by the normalized 128-point Walsh-Hadamard transform (orthonormal, zero shared memory via warp shuffles)
  before rounding; values are stored directly. The 40 fixed-size sliding-window rings stay in FP8 (84.5 MiB total at any
  context length). Decode and prompt kernels unpack E2M1 × E4M3 directly to exact fp16 tiles for tensor-core attention; parked
  conversations tag full-attention cells as format 5.
- **Slices:** both INT8 readers split a full-cache row's keys into slices of whole 128-key passes, sized by the row's own
  key count, and merge them in fp32 in slice order. The most slices an INT8 row takes follows the card's multiprocessor
  count (the count whose launches end in whole waves, 63 on an 84-SM card, logged at load as `attention slices`). A row
  of more than 128 keys a slice at that count can take larger slices than at 64: at 63, exactly the rows that would take
  64 slices; at a smaller count, more rows. Moving the slice boundaries changes the fp32 merge order and, in the
  tensor-core reader, the running maximum a tile's probabilities are taken against before they round to fp16, so such a
  row can round differently from a card with another count. On one card, a row's bits do not depend on its window. FP16
  and FP8 caches take at most 64 slices on every card.

### Cost of the tensor-core INT8 reader

The tensor-core reader (full-attention rows of an INT8 cache at 32,768 keys and more) rounds the query and the softmax probabilities to fp16 where the scalar reader keeps fp32, so it is a distinct rounding and costs a little quality. It acts only under `--kv int8`; `--kv fp16` and `--kv fp8` keep their own tensor-core reader and shallower INT8 rows the scalar reader, unchanged.

Two measurements against the scalar INT8 reader of the same build, with the same weights and forced tokens (and the same expert placement, except where a row says otherwise).

The BF16-reference gate cannot reach the shipped path (its rows are 512 keys, below the cutoff), so it runs as a stress probe: a build with the cutoff at 1 sends every row through the tensor-core reader. The deltas are paired per scored row.

The depth the probe cannot reach is measured by scoring 1,000 forced tokens after each of 8 distinct 131,072-token prompts (a code corpus under a chat framing: the absolute NLL is high and only the paired differences carry meaning). The paired dNLL is the 95% interval over the 8,000 tokens; the scalar reader run twice scores byte-identically, so a difference is the reader and not run-to-run noise. A flip is a token whose NLL differs by more than 5 nats.

56 of the flips are at the same token in both comparisons. Flips go both ways at about equal rates, and the mean shift is inside its interval; the reader moves the deep output no more than changing the cache format does, though the fp16 row also changes the expert placement, so it is a yardstick and not a pure cache-format cost.

## Against the reference

The base: the official release with its routed experts dequantized to BF16 (llama.cpp 29b52d398, `convert_hf_to_gguf
--outtype bf16`), through `llama-perplexity`, wikitext-2, 100 chunks of 512, `-b 8192 -ub 8192`; `inkling2-bf16-base.kld`, base
PPL 7.0714. transformers' implementation on the CPU agrees with it (chunks 0 and 1: KLD 0.0017 and 0.0019, top-1 98.4% and
97.7%).

The GSQ-RCO pack keeps ISTA-DASLab's IQ1_S to IQ3_S gate/up and Q2_0/IQ4_NL down experts as stored, so its cost is the
quantization's own: it is an opt-in pack for cards the release pack does not fit, not a default.

## Decode: INT8 vs FP8

| Run | KV format | tok/s | Accept % | Draft len |
| --- | --- | ---: | ---: | ---: |
| A1 | INT8 | 381.8 | 67.2% | 1.48 |
| B1 | FP8 | 388.6 | 62.4% | 1.77 |
| B2 | FP8 | 388.9 | 63.1% | 1.75 |
| A2 | INT8 | 383.8 | 67.2% | 1.54 |
| Mean | INT8 | 382.8 | — | — |
| Mean | FP8 | 388.8 | — | — |

FP8 was 1.6% faster in this short-context decode ABBA.

## Pinned-placement decode windows

| KV format | Mean tok/s | Mean ms/window | Mean passes/s | Mean acceptance |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 402.9 | 5.53 | 181.0 | 70.2% |
| FP8 | 386.4 | 5.40 | 185.4 | 64.6% |
| INT8 | 387.9 | 5.26 | 190.3 | 67.6% |

## 16K prefill memory check

| KV format | Prefill tok/s | Result |
| --- | ---: | --- |
| FP16 | 17,639 | Pass |
| FP8 | 17,647 | Pass |
| INT8 | 17,118 | Pass |

Staging is sized for the widest row format (FP16's 256 bytes, not INT8's 144), so every format fits.

## Fully resident 512K capacity

| KV format | Decode tok/s | Accept % | Draft len | Result |
| --- | ---: | ---: | ---: | --- |
| FP8 | 353.8 | 60.9% | 1.93 | Pass |
| INT8 | 313.0 | 67.2% | 1.51 | Pass |

## VRAM use at 256k context

| KV format | Total VRAM used | Above idle | Saved vs FP16 |
| --- | ---: | ---: | ---: |
| FP16 | 30,192 MiB (29.48 GiB) | 28,297 MiB | — |
| FP8 | 25,840 MiB (25.23 GiB) | 23,945 MiB | 4,352 MiB (4.25 GiB) |
| INT8 | 26,366 MiB (25.75 GiB) | 24,471 MiB | 3,826 MiB (3.74 GiB) |

The INT8 row-writer parity matched the CPU reference for 257 rows of width 128. Dequantized max absolute error was 0.00559; the microbench took 2.81 µs for 4,096 rows at 957 GB/s.

## NVFP4 KV microbench and long-context check

| Depth | FP16 (µs) | INT8 (µs) | FP8 (µs) | NVFP4 (µs) | NVFP4 vs FP8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 240.1 | 440.4 | 148.1 | 127.3 | −14.0% |
| 65,536 | 474.2 | 370.1 | 297.6 | 287.9 | −3.3% |
| 131,072 | 896.0 | 635.1 | 510.0 | 529.3 | +3.8% (window 508.1 vs 553.4, −8.2%) |
| 262,144 | 1,814.0 | 1,180.8 | 984.0 | 999.9 | +1.6% (window 971.6 vs 1,040.8, −6.6%) |

## Drafting

Compare the startup expert counts before comparing `--spec 1` with drafting enabled. The drafter takes room on the main
card for its weights, buffers and K/V. An expert displaced to the CPU can round differently. As the context grows,
check the `elastic spill` lines too. The card can give up expert copies to make room for K/V.

On the MX8 pack with FP8 K/V, plain decoding and DSpark (`--spec 5`) matched for all 128 greedy tokens after each
of four prompts (8,192, 32,768, 131,072 and 250,000 tokens) with every expert on the card. In a peer run with
experts also on the CPU, the CPU count at startup rose from 1,095 to 1,354 with drafting enabled. The first
differences were at tokens 8, 16, 10 and 16 respectively, counting from one. The two runs changed both drafting
and placement, so these differences alone cannot identify a verification error.

The DSpark drafter only proposes; the target checks every draft, and a decode row rounds the same in any window. In the checks
run with the drafter's K/V in fp16 (prose, struct and conversation, after short and 16K-token prompts, and a 2,405-token
prompt), greedy output with drafting equalled plain greedy output: an observation for those configurations, not a
guarantee.

With `--kv int8`, `fp8` or `nvfp4` the drafter's full layer keeps its K/V in int8 (2.06 KiB a position instead of 4 KiB).
That changes which tokens it drafts, and the VRAM it frees goes to experts, so the expert placement moves (with `--kv int8`
at `--max-context 262144` on a 16 GB card, 2,124 experts in RAM instead of 2,236). The target still verifies every token, but served output is not that of
an fp16 drafter: greedy decodes after 32K and 131K prompts part from the fp16 drafter's at tokens 71 and 40, and the BF16
gate over 20 chunks moves mean KLD 0.00300 -> 0.00357 (+0.00056 +/- 0.00039), PPL +0.05% and top-1 +0.02 points, with 5
rows carrying almost all of the KLD change. These runs differ in placement and drafter cache at once, so they do not say
which of the two moves the output.

The DFlash 2 drafter's window attention deals a block's 32-cell key chunks over a quarter as many splits as its ring holds
chunks, the same for every block, alone or batched: a block's rows round the same at any depth, slot count and mix of
depths, but not as the target-shaped plan of more, shorter splits would round them. This moves only which tokens it drafts.

With a draft vocabulary (`--draft-vocab`, or the shipped `data/draft-vocab/inkling2-dflash2.txt`), the DFlash 2 drafter
proposes only listed tokens: its head screens the listed rows in NVFP4, the best of each 4,096-column chunk (up to 64)
are rescored on the target's Q8 head as before, and the selector holds the listed rows on the card (an unlisted anchor's
row is read from host memory, bitwise the same values). One session screens its head in NVFP4 as the batched drafter
does, with or without the list (it ran a Q8 product over the whole head before), so its drafts can differ from before. The tail mass behind each draft's confidence covers the listed tokens
only, so confidences read slightly higher and window widths can change. The target still verifies every token: greedy
output equals the whole-vocabulary drafter's when the expert placement is the same (checked on 8 prompts of 128 tokens
at 20K context, both builds held to one expert map). The VRAM it
frees (~370 MiB) goes to experts, so placement moves (at `--max-context 262144` on a 16 GB card, 1,993 experts in RAM
instead of 2,074): an expert computed on the card instead of the CPU rounds as the card does
([Where each stage rounds](#where-each-stage-rounds)).

The prompt attention and the FP4 experts round a row the same at any chunk width (the parity test checks both, the experts
in an 8,192-row chunk against a 256-row one); Q8_0 experts through MMQ do not, since MMQ splits K by the chunk. The
drafter's context of a chunk's rows comes from MMQ products over the whole chunk, so its last bits follow the chunk's width:
a read that runs 8,192-row chunks (more than 4,096 tokens, experts in RAM) gives the drafter other bits than 4,096-row
chunks would, and its drafts can differ (the target still checks every one).
