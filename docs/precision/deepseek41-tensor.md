# DeepSeek 1214 tensor checks

The two-device probes compare the original quantized matrices against block-aligned partitions with
FP32 reduction. A compatible local pack is required. Build with `BUILD_TESTING=ON` and run the two
commands in separate processes with no other `BASALT_DS41_*` settings:

```sh
cmake --build build --target ds41_tp_pair_parity ds41_tp_shard_parity
BASALT_DS41_TP_CHECK=1 build/ds41_tp_pair_parity "$PACK"
(
  for feature in CHECK RETURN COLUMNS KEYS REUSE_KEYS ROW_FORK HEAVY_FIRST SPREAD CREDIT ADAPT \
                 BALANCE_FETCH PAIR_RARE PUSH_ROWS PUSH_HEADS RINGS LEND; do
    export "BASALT_DS41_TP_${feature}=1"
  done
  export BASALT_DS41_TP_LOAD=3 BASALT_DS41_TP_FETCH=4 BASALT_DS41_TP_PLACEMENT=5
  build/ds41_tp_shard_parity "$PACK"
)
```

Results on the IQ3_XXS pack with MXFP8 Engram, revision `ae0fccfd1974`. Relative error is
`norm(candidate - reference) / norm(reference)`. Maxima are over all cases in each group.

| Probe | Cases | Maximum relative L2 | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| Projection pairs, including shared FFN | 144 | 1.366e-4 | 5.176e-2 |
| Attention projection after matching inputs | 51 | 2.778e-7 | 7.153e-7 |
| Routed experts | 176 | 1.251e-4 | 3.610e-3 |

All 27 single-segment controls matched exactly. The separate end-to-end attention check reached
3.557e-5 relative error against the unsplit implementation (limit 5e-4). The probes also check slot
bytes, remapping, direct launches and captured execution. These tolerances apply to intermediate
values. They cannot establish greedy identity, perplexity or whole-model quality. Adaptive placement
can change CPU and GPU rounding between passes.

For dynamic vision, check the transition from text generation to an image. With the paired cache,
decode pages and compact layout enabled, generate a long enough text reply to grow the temporary
pages. Then send two images with opposite left/right colors, one per request. Check both answers
and a subsequent text continuation with the same VRAM reserve. At first encoder load the paired
cache must return its decode pages, including any partially filled extension. The compact probe
checks that the base shards survive this trim and that the cache can grow again.
