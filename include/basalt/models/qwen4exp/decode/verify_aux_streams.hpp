// include/basalt/models/qwen4exp/decode/verify_aux_streams.hpp - the auxiliary CUDA streams a Verifier's windows use
//
// A device gets exactly one auxiliary pair: the lazy GDN commit stream with its fork/join events (compute capability
// 9.0+), or the L2 read-ahead stream with its events (older devices). Verifier::lazy_on() keys off the lazy stream, so
// creating that pair beside the MoE tail on an older device would turn the lazy commit on there, where its blocks wait
// inside a full grid (deadlock) or its commit alone costs more than the read-ahead it replaces.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::qwen4exp {

/// The streams and fork/join events the verify windows use beside the compute stream.
struct VerifyAuxStreams {
    cudaStream_t lazy = nullptr;                     ///< lazy GDN commit stream (CC 9.0+ only)
    cudaEvent_t lazy_fork = nullptr, lazy_join = nullptr;
    cudaStream_t ahead = nullptr;                    ///< L2 read-ahead stream (below CC 9.0 only)
    cudaEvent_t ahead_fork = nullptr, ahead_join = nullptr;
};

/// Create the pair for `lazy_commit` (true on compute capability 9.0+): the lazy GDN commit stream and its fork/join
/// events, or the L2 read-ahead stream and its events.  The other pair stays null.  Pass an unset set: `aux` is reset
/// first (any handles it already held are not destroyed).  On failure every handle created here is destroyed again,
/// `aux` is left empty and `err` names the pair that failed.
inline bool create_verify_aux_streams(bool lazy_commit, VerifyAuxStreams& aux, std::string& err) {
    aux = VerifyAuxStreams{};
    const auto destroy_all = [&aux] {
        if (aux.lazy) cudaStreamDestroy(aux.lazy);
        if (aux.lazy_fork) cudaEventDestroy(aux.lazy_fork);
        if (aux.lazy_join) cudaEventDestroy(aux.lazy_join);
        if (aux.ahead) cudaStreamDestroy(aux.ahead);
        if (aux.ahead_fork) cudaEventDestroy(aux.ahead_fork);
        if (aux.ahead_join) cudaEventDestroy(aux.ahead_join);
        aux = VerifyAuxStreams{};
    };
    cudaStream_t& stream = lazy_commit ? aux.lazy : aux.ahead;
    cudaEvent_t& fork = lazy_commit ? aux.lazy_fork : aux.ahead_fork;
    cudaEvent_t& join = lazy_commit ? aux.lazy_join : aux.ahead_join;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join, cudaEventDisableTiming) != cudaSuccess) {
        destroy_all();
        err = lazy_commit ? "verify: lazy commit stream create failed" : "verify: L2 read-ahead stream create failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp
