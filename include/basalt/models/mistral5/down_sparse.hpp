// include/basalt/models/mistral5/down_sparse.hpp - a decode window's MLP output product read by columns.
//
// An MLP's hidden values go through a squared ReLU: in Mistral 5 Nano's four dense MLPs only a third of the 12,288 columns hold
// anything but zeros in any row of a three-row window, in the experts' shared MLPs six in ten. The row-major product reads the whole
// matrix, and its time is the card's memory. A copy of the matrix by columns reads the columns that count alone.
#pragma once

#include <cstddef>

namespace basalt::models::mistral5 {

constexpr int kSparseRows = 4;       ///< the window rows one launch takes
constexpr int kSparseTile = 128;     ///< `rows` is a multiple of it

/// The bytes of the copy by columns of a block_mxfp8 matrix [rows][K]: codes [K][rows], then scales [K / 32][rows].
size_t down_sparse_bytes(int K, int rows);
/// Makes it on the card from the pack's rows ([rows][K / 128] blocks of 132 bytes).
void down_sparse_pack(const void* mxfp8, int K, int rows, void* out, void* stream);
/// y[t][r] = sum over k of W[r][k] x[t][k] for t < ncols (1 to kSparseRows), x the rows' q8_1 blocks [ncols][K / 32]
/// (kernels/native_mmvq.hpp). The sums run over the columns in order within fixed parts, so a row's bits do not depend on the rows
/// beside it.
void down_sparse(const void* packed, const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream);

}  // namespace basalt::models::mistral5
