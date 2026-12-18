// ---- v3 (fp16, int8 or NVFP4 KV; adapted from Infernix, Apache-2.0, see THIRD_PARTY_LICENSES): each warp owns whole 16-cell tiles (cells w, w+4, ... of the list), runs q.k and p.v over all
// 256 dims with a single FP16 MMA (FP32 accumulate) and keeps its own online softmax and output accumulators in
// registers. Warps never sync during the loop; one merge at the end combines the four partial softmaxes. Each warp
// gathers its own tiles with cp.async into a private double-buffered stage. NVFP4 rows stage RAW and each lane
// decodes the code bytes its own MMA B fragments need straight into FP16, so only their scales are decoded into
// shared memory; the MMA path is then int8's with 4x the scale groups.
constexpr int TILE = 16;                   // cells per warp tile
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;               // bytes of one FP16 q row
constexpr int KROW = HD;                   // bytes of one int8 K or V row
constexpr int HALF_BYTES = TILE * KROW + TILE * 8;   // int8 K (or V) codes, then their scales (4 halves a cell)

constexpr int F16_ROW = HD * 2;                 // bytes of one fp16 K or V row
constexpr int F16_TILE_BYTES = TILE * F16_ROW;  // one fp16 K (or V) tile

// the v3 kernel's KV kinds: fp16 pools, int8 pools, NVFP4 pools (raw rows, decoded into the fragments at use),
// q4_0 pools (raw rows, decoded into the fragments at use - same 144-byte block_q4_0 geometry as NVFP4),
// K8V4 (int8 K pools + rotated q4_0 V raw rows) and K8V5 (rotated Q8_0 K raw rows + Q5_1 V raw rows)
constexpr int KV3_FP16 = 0, KV3_INT8 = 1, KV3_NVFP4 = 2, KV3_Q4_0 = 3, KV3_K8V4 = 4, KV3_K8V5 = 5;
constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // 144 B: one NVFP4/q4_0 row, 8 blocks x 18 B
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;      // the raw NVFP4 tile (16 x 144 = 2304 B) cp.async stages
constexpr int NV4_SCALE_BYTES = TILE * 32;          // NVFP4: 16 FP16 scales (E4M3) per cell instead of 4
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // the raw rows, then their decoded scales
constexpr int NV4_RAW_OFF = 0;                      // the raw tile stages at the slot's start
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;        // and the scales right after it, where ksc / vsc read them
// q4_0: the raw rows only (its 8 fp16 scales per cell are read from the raw blocks where used - no decode pass)
constexpr int Q4_TILE_BYTES = NV4_RAW_BYTES;
// K8V5: K Q8_0 blocks (34 B each, 272 B a row), V Q5_1 blocks (24 B each, 192 B a row); both 16-byte aligned rows
constexpr int K8V5_KROWB = (HD / K8V5_BLOCK) * (int) sizeof(block_q8_0_kv);
constexpr int K8V5_VROWB = (HD / K8V5_BLOCK) * (int) sizeof(block_q5_1_kv);
constexpr int K8V5_KTILE = TILE * K8V5_KROWB;       // 4352 B; the V tile (3072 B) fits in one stage slot

// A warp's stage is one K tile and one V tile (int8 or NVFP4 codes with their scales, or fp16 rows), each refilled as soon as it
// is consumed: the int8 block's shared memory then lets two blocks share an SM, as its registers do.
template <int KIND>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES
                               : KIND == KV3_Q4_0 ? Q4_TILE_BYTES
                               : KIND == KV3_K8V5 ? K8V5_KTILE
                               : HALF_BYTES;
    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
    // the merge's rows overlay the stages, a slice of the dims at a time. NVFP4's slot is only its raw tile plus
    // the scales, so it takes four passes to fit the rows under it.
    static constexpr int PASSES = KIND == KV3_FP16 ? 1 : (KIND == KV3_NVFP4 || KIND == KV3_Q4_0) ? 4 : 2;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // merge row stride in floats
};
static_assert(NWARP * 12 * Smem3<KV3_FP16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_INT8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_INT8>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_Q4_0>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_Q4_0>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_K8V4>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_K8V4>::STAGE, "merge rows overlay the stages");
static_assert(NWARP * 12 * Smem3<KV3_K8V5>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_K8V5>::STAGE, "merge rows overlay the stages");
// ROT (the gated NVFP4 kernel, below) parks its normalized output rows in two more slices after the merge rows and
// two more in S.q, 12 rows x HD / PASSES floats each (NVFP4 merges in four passes, so a slice is 12 x 64 floats).
static_assert((NWARP * 12 * Smem3<KV3_NVFP4>::OSTRIDE + 2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES)) * 4 <=
              NWARP * 2 * Smem3<KV3_NVFP4>::STAGE, "the ROT output slices fit after the merge rows");
static_assert(2 * 12 * (HD / Smem3<KV3_NVFP4>::PASSES) * 4 <= (int) sizeof(Smem3<KV3_NVFP4>::q),
              "the ROT output slices fit in S.q");

// 16-byte chunk c of row r lives at c ^ (r & 7): the rows one ldmatrix reads hit distinct banks.
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else if constexpr (BYTES == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 4 : 0));
    }
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}
__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// MMA k position {2t, 2t+1 | 2t+8, 2t+9} of a 16-wide step takes dims {4t..4t+3} of a code row (what one
// ldmatrix lane receives), so q is stored in that order and the dot product is unchanged.
__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

// Four int8 codes (dims d..d+3 of a K row) as the two FP16 B registers of one k step, widened exactly.
__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

// One transposed-ldmatrix lane of an int8 [cell][dim] tile holds {V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]}: the
// FP16 B pairs {V[k][d], V[k+1][d]} (even) and {V[k][d+1], V[k+1][d+1]} (odd), each code widened exactly and
// multiplied once by its cell's scale (scales = {s_k, s_k+1}).
__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// The two FP16 B registers of one 16-dim NVFP4 K group, from the four raw code bytes the lane's fragment needs (byte
// j of a block holds dim j's low nibble and dim 16 + j's high one): h = 0 for the low nibbles (group 2b), 1 for the
// high ones (group 2b + 1). b0 = {c0, c1} and b1 = {c2, c3} - the same registers widen_codes builds from the same
// four codes - each multiplied by scale, the key's FP16 scale for this group broadcast to both halves: code x scale
// is exact in FP16 (|code x scale| <= 6 x 448 = 2,688, at least 2^-10 when not zero, at most 8 significant bits), so folding it in costs
// nothing and lets every group accumulate into the same score.
__device__ __forceinline__ void nv4_k_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;   // {c0, c1} and {c2, c3} for h = 0
    const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    b0 = *reinterpret_cast<const uint32_t*>(&l);
    b1 = *reinterpret_cast<const uint32_t*>(&hh);
}

__device__ __forceinline__ void nv4_v_frag_decoded(const uint32_t (&d)[4], int h, __half2 scale, uint32_t& even,
                                                   uint32_t& odd) {
    const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
    const uint32_t p0 = __byte_perm(d[0], d[2], sel), p1 = __byte_perm(d[1], d[3], sel);
    const __half2 ve = __hmul2(*reinterpret_cast<const __half2*>(&p0), scale);
    const __half2 vo = __hmul2(*reinterpret_cast<const __half2*>(&p1), scale);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// q4_0 K fragment: the lane's four code bytes hold one nibble (h = 0: low nibble = dims 0..15 of a 32-block, h = 1:
// high nibble = dims 16..31) per dimension; (nibble - 8) is the signed code, widened exactly to two half2 B registers
// and multiplied once by the block's fp16 scale (code x scale is exact in FP16: |code x scale| <= 8 x |max|/8).
__device__ __forceinline__ void q4_k_frag(uint32_t w, int h, __half2 scale, uint32_t& b0, uint32_t& b1) {
    const uint32_t codes = __vsub4((w >> (4 * h)) & 0x0F0F0F0Fu, 0x08080808u);
    uint32_t lo, hi;
    widen_codes(codes, lo, hi);
    const __half2 l = __hmul2(*reinterpret_cast<const __half2*>(&lo), scale);
    const __half2 hh = __hmul2(*reinterpret_cast<const __half2*>(&hi), scale);
    b0 = *reinterpret_cast<const uint32_t*>(&l);
    b1 = *reinterpret_cast<const uint32_t*>(&hh);
}

// q4_0 V fragment: w0 = bytes (d, d + 1) of key row k, w1 = the same of row k + 1, so the packed word is
// {V[k][d], V[k][d + 1], V[k + 1][d], V[k + 1][d + 1]}'s nibbles - the shape ldsm_x4_t handed over for int8. The
// nibble-h codes become signed int8 codes and decode_v_pair widens the even/odd pairs and applies the block's scale.
__device__ __forceinline__ void q4_v_frag(uint32_t w0, uint32_t w1, int h, __half2 scale, uint32_t& even,
                                          uint32_t& odd) {
    const uint32_t word = w0 | (w1 << 16);
    const uint32_t codes = __vsub4((word >> (4 * h)) & 0x0F0F0F0Fu, 0x08080808u);
    decode_v_pair(codes, scale, even, odd);
}

// The gate: attention's normalized value x times sigmoid of q_full's gate half y, as FP16 bits - gate_attn's
// expression, so the same bits. One definition for the merge epilogue and for ROT's, which gates after the
// rotation back.
__device__ __forceinline__ uint16_t gate_out(float x, float y) {
    return __half_as_ushort(__float2half_rn(x * (1.0f / (1.0f + expf(-y)))));
}

