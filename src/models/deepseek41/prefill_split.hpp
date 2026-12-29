// Temporary peer helpers belong to the prefill workspace for the duration of a read.
#pragma once
#include "models/deepseek41/prefill_internal.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/prefill/peer_share.hpp"

namespace basalt::models::deepseek41 {
class DsModel;
class LayerOps;
namespace prefill_detail {
void plan_split_shares(DsModel& m_, int cap_, const int dev_[2], LayerOps* const op_[2], Card cd_[2],
                       int total_tokens, bool allow_skip, int skip, std::unique_ptr<prefill::PeerShare> split_share_[2],
                       prefill::ShareRates helper_rates_[2], std::unique_ptr<StqPeerPrefill> split_stq_[2],
                       bool& split_share_skip_);
}  // namespace prefill_detail

}  // namespace basalt::models::deepseek41
