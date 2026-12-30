// Opt-in 1214 decode policy. An independent segment is one writer, not
// one token: a single long speculative window must never trigger this.
#pragma once
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace basalt::core::tp_busy {
struct BusyPlan {
    uint8_t at=0, rows=0, fetch=0, link=0;
    bool active(int writers) const { return at && writers>=at; }
    static bool valid(int a,int r,int f,int l) {
        if (!a) return !r && !f && !l;
        return a>=2 && a<=16 && r>=0 && r<=2 && f>=1 && f<=16 && (l==0 || (l>=10 && l<=90));
    }
    static bool parse(std::string_view s,BusyPlan& out) {
        int v[4]{};
        for (int j=0;j<4;++j) {
            if (s.empty()) return false;
            const auto p=std::from_chars(s.data(),s.data()+s.size(),v[j]);
            if (p.ec!=std::errc{}) return false;
            s.remove_prefix(p.ptr-s.data());
            if (j<3) {
                if (s.empty() || s.front()!=' ') return false;
                s.remove_prefix(1);
            }
        }
        if (!s.empty() || !valid(v[0],v[1],v[2],v[3])) return false;
        out={uint8_t(v[0]),uint8_t(v[1]),uint8_t(v[2]),uint8_t(v[3])};
        return true;
    }
    // One job streams a distinct packed expert. Extra rows reuse its
    // weights. Cost in microseconds for the 22-worker EPYC pool.
    static constexpr int cpu_us(int rows) { return rows ? 170+42*(rows-1) : 0; }
    // Compare the CPU finish with both concurrent copies. On this host the
    // last upload still has its product and reduction to run. Each prefix
    // removes particular jobs, including all their repeated input rows.
    int price(int unit,int jobs,int entries,const int* repeated,bool admitted,
              uint64_t left,uint64_t right) const {
        const int copy=int((std::max(left,right)*link*10+(1u<<22))>>23);
        const int n=std::min<int>(fetch-int(admitted),jobs);
        int cost=unit*jobs+42*(entries-jobs);
        int chosen=int(admitted),best=std::max(cost,admitted?copy+120:0);
        for (int j=0;j<n;++j) {
            const int k=j+1+int(admitted);
            cost-=unit+42*repeated[j];
            const int finish=std::max(cost,k*copy+120);
            if (finish>=best) break;
            best=finish;
            chosen=k;
        }
        return chosen;
    }
    // link is tens of microseconds per 8 MiB on one link. Both ranks
    // upload concurrently. Charge an admission against both links, and
    // stop at the minimum predicted time of the slower processor.
    int quota(int jobs,int entries,bool admission,uint64_t left,uint64_t right) const {
        if (!link) return std::min<int>(fetch,(jobs+int(admission)+(entries-jobs)/2)/3);
        const uint64_t bytes=std::max(left,right);
        const int transfer=int((bytes*link*10+(1u<<22))>>23);
        const int n=jobs+int(admission);
        int best=int(admission), time=cpu_us(1)*jobs+42*(entries-jobs);
        for (int k=best+1;k<=std::min<int>(fetch,n);++k) {
            // Repeated experts are sent first. The final assignment also
            // accounts for the cache's promotion and peer-only hits.
            const int remain=n-k;
            const int cost=std::max(remain*cpu_us(1)+42*std::max(0,entries-jobs-(k-int(admission))),k*transfer);
            if (cost>=time) break;
            time=cost;
            best=k;
        }
        return best;
    }
};
inline std::atomic<BusyPlan> busy_plan{BusyPlan{}};
inline BusyPlan busy() { return busy_plan.load(std::memory_order_relaxed); }
enum Wide : unsigned { Early=1, Engram=2, Features=4, Peer=8, Ties=16, Costs=32, SendHits=64, CpuCuts=128 };
inline unsigned wide_options=0;
inline bool wide_check=false;
// Only the caller of split_multi_batch reads this. It publishes the
// resulting ranges to the workers through the pool's existing epoch.
inline thread_local bool wide_cpu_cuts=false;
inline bool parse_wide(std::string_view s,unsigned& flags) {
    if (s.empty()) return false;
    unsigned mask=0;
    const auto result=std::from_chars(s.data(),s.data()+s.size(),mask);
    if (result.ec!=std::errc{} || result.ptr!=s.data()+s.size() || mask>255) return false;
    flags=mask;
    return true;
}
inline bool configure_busy() {
    const char* names[]={"BASALT_DS41_TP_BUSY_AT","BASALT_DS41_TP_BUSY_ROWS",
                         "BASALT_DS41_TP_BUSY_FETCH","BASALT_DS41_TP_BUSY_LINK"};
    int values[4]{};
    for (int i=0;i<4;++i) if (const auto v=std::getenv(names[i])) {
        const auto end=v+std::strlen(v);
        const auto result=std::from_chars(v,end,values[i]);
        if (result.ec!=std::errc{} || result.ptr!=end) return false;
    }
    if (!BusyPlan::valid(values[0],values[1],values[2],values[3])) return false;
    unsigned flags=0;
    if (const auto v=std::getenv("BASALT_DS41_TP_WIDE_DECODE")) {
        if (!parse_wide(v,flags) || !values[0]) return false;
    }
    wide_options=flags;
    wide_check=std::getenv("BASALT_DS41_TP_WIDE_DECODE") &&
               std::getenv("BASALT_DS41_POLICY_TEST") && std::getenv("BASALT_DS41_TP_CHECK");
    busy_plan.store({uint8_t(values[0]),uint8_t(values[1]),uint8_t(values[2]),uint8_t(values[3])});
    return true;
}
} // namespace basalt::core::tp_busy
