// include/basalt/models/qwen4exp/kernels/kv_turbo3.hpp - TurboQuant turbo3 KV storage for the QSA layers
// (`--kv turbo3`, docs/design/turboquant-kv-format.md, T2).
//
// Ported from TheTom/llama-cpp-turboquant (MIT) via include/basalt/kernels/kv_turbo.hpp (the shared
// host/device core: block layouts, N(0, 1/128) Lloyd-Max codebooks, random-sign WHT).
//
// Layout: per KV head, per cell, per side (K and V alike) two 128-value groups, one 50-byte block_turbo3
// each: uint16 fp16 corrected norm, 32 B low-2-bit indices, 16 B sign plane (3 + 1 bit split, the k8v5
// fifth-bit precedent). 100 B per head per side, 200 B per head for K and V, 400 B per cell for both heads
// (vs 576 for q4_0, 1,056 for INT8).
//
// The values are stored ROTATED (signs1 -> FWHT-128 -> signs2, per 128-dim group): the attention consumes
// the rotated space directly (<Rq, Rk> = <q, k> when the query is rotated the same way) and the attention
// output is rotated back with the inverse transform (tq_rotate_inv). The blocks carry the CORRECTED norm
// (the group norm over the reconstructed direction's norm), like the reference quantizer.
#pragma once

#include "basalt/kernels/kv_turbo.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

inline constexpr int TQ3_HEAD_DIM = 256;   ///< the Qwen4exp QSA head width this format is laid out for

static_assert(sizeof(block_turbo3) == 50, "block_turbo3 must be 50 bytes (2 + 32 + 16)");

#if defined(__CUDACC__)
#define KV_TQ_HD __host__ __device__
#else
#define KV_TQ_HD
#endif
/// Bytes per cell and KV head on one side: head_dim / 128 blocks of 50 B -> 100 for head_dim 256.
KV_TQ_HD inline uint64_t kv_turbo3_side_bytes_per_head(int64_t head_dim) {
    return (uint64_t) (head_dim / TQ_GROUP) * sizeof(block_turbo3);
}
inline uint64_t kv_turbo3_key_bytes_per_head(int64_t head_dim) { return kv_turbo3_side_bytes_per_head(head_dim); }
inline uint64_t kv_turbo3_value_bytes_per_head(int64_t head_dim) { return kv_turbo3_side_bytes_per_head(head_dim); }
/// Bytes per cell (one token, one layer) for both KV heads and both sides: 400 for head_dim 256.
inline uint64_t kv_turbo3_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_turbo3_side_bytes_per_head(s.head_dim) * 2;
}
inline uint64_t kv_turbo3_bytes_per_head(int64_t head_dim) { return kv_turbo3_side_bytes_per_head(head_dim) * 2; }

/// Append the (raw, un-rotated) cell at step[kStepPos]. Graph-capturable: the position and page come from
/// device memory. `kcur`/`vcur` are [n_head_kv, head_dim] floats; the kernel normalizes, rotates and
/// quantizes each 128-group. With KV streaming, `hk_tq`/`hv_tq` are the host copies at the identity row.
void kv_append_turbo3_step(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, const int32_t* step,
                           const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                           uint8_t* hk_tq = nullptr, uint8_t* hv_tq = nullptr);

/// The prompt path: T consecutive cells from pos0; K/V [T, n_head_kv, head_dim] floats (raw, un-rotated).
void kv_append_turbo3(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, int64_t pos0, int64_t T,
                      const float* K, const float* V, const QsaShapes& s, void* stream,
                      uint8_t* hk_tq = nullptr, uint8_t* hv_tq = nullptr,
                      uint8_t* sk_tq = nullptr, uint8_t* sv_tq = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (ROTATED space:
/// the scalar dequant of each block, as kv_gather_k8v5_step returns the rotated q8/q5 values).
void kv_gather_turbo3_step(const uint8_t* k_tq, const uint8_t* v_tq, const int32_t* page_table, const int32_t* ids,
                           const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                           uint16_t* v_scratch, void* stream);

/// Rotate n_rows rows of `rows` 128-dim groups in place with the forward turbo rotation (signs1 -> FWHT ->
/// signs2) - the query side of token <Rq, Rk> = <q, k>. Each row is head_dim floats (2 groups for 256).
void kv_turbo3_rotate_rows(float* x, int64_t n_rows, int64_t head_dim, void* stream);

/// The inverse rotation on the attention output (a mix of rotated values), in place, per 128-dim group.
void kv_turbo3_unrotate_rows(float* x, int64_t n_rows, int64_t head_dim, void* stream);

}  // namespace basalt::kernels
