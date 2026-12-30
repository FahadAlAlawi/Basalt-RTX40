# Matched routed decode on two Ada GPUs

Use this experimental option when CPU and GPU expert placement varies and
you want the same rounding for a routed decode product. Leave it unset for
the faster integer path. Changing the option requires a fresh conversation
cache. The weights and pack format stay unchanged.

Start from a working DeepSeek-V4.1-Flash 1214 compact tensor configuration
on two peer-accessible Ada cards. Set `BASALT_DS41_TP_COMPACT=1` and
`BASALT_DS41_TP_FP16_DECODE=1` in that environment. The earlier draft's
`BASALT_DS41_TP_FP16` switch has been retired. This version keeps MMQ for
prompt groups, where using the matched decode arithmetic was expensive.

The CPU needs x86-64 AVX2, FMA and F16C. The path expects 40 layers,
5120 input columns, 2304 hidden columns and a positive SwiGLU clamp.
Each layer needs uniform gate/up types (Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS or
IQ2_S) and a supported down type (Q3_K, IQ3_S or MXFP4). Unsupported
layouts fail at startup. STQ and non-peer configurations are outside the
tested scope.

The input and clamped SwiGLU output round to FP16. Both devices reconstruct
packed weights in FP32. The CPU follows the GPU's lane accumulation and
reduction tree and adds the two partial down products in the same order.
The low shard has 1280 columns on even layers and 1024 on odd layers.
Q3_K and MXFP4 unpack into registers. With balanced fetch enabled, the
FP16 path divides weighted misses by two; the integer path still divides by
three. `BASALT_DS41_TP_FETCH=4` caps transfers in the measured setup.

Build `ds41_tp_fp16_parity` and run `build/ds41_tp_fp16_parity "$PACK"`
with the supported IQ3 pack. The test launches the GPU shards in turn,
joins their outputs on the host, then checks single and grouped CPU calls,
empty groups, hidden values and shuffled destinations. All 79,462,400
joined FP32 elements matched on a pair of RTX 4090 D cards in the combined
build with the separate attention and router changes. This test does not
cover every prompt path, concurrent schedule or final answer. The original
compact branch's public perplexity difference and later-start slowdown
still need controlled comparisons.
