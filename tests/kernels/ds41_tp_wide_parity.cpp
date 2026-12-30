#include "basalt/platform/process.hpp"
#include "basalt/core/tp_busy.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

int main() {
    using namespace basalt::core::tp_busy;
    unsigned mask=0;
    for (const auto* s:{"","-1","01x","1 "," 1",":1","256","4294967304"})
        assert(!parse_wide(s,mask) && !mask);
    assert(parse_wide("255",mask) && mask==255);
    basalt::platform::set_env("BASALT_DS41_TP_WIDE_DECODE","255");
    assert(!configure_busy());
    basalt::platform::set_env("BASALT_DS41_TP_BUSY_AT","8");
    basalt::platform::set_env("BASALT_DS41_TP_BUSY_ROWS","1");
    basalt::platform::set_env("BASALT_DS41_TP_BUSY_FETCH","6");
    assert(configure_busy() && !wide_check && busy().active(8) && wide_options==255);
    basalt::platform::set_env("BASALT_DS41_POLICY_TEST","1");
    basalt::platform::set_env("BASALT_DS41_TP_CHECK","1");
    assert(configure_busy() && wide_check);
    int checks=0;
    constexpr uint64_t mb=1024*1024;
    for (int limit:{1,4,6,12,16}) for (int link:{10,24,32,36,42,90})
        for (int unit:{90,130,170,260,310}) for (int jobs=0;jobs<=96;++jobs)
            for (int multiplier:{0,1,3}) for (int admitted:{0,1}) {
                int repeats[96]{},total=0;
                for (int j=0;j<jobs;++j) total+=(repeats[j]=multiplier*(j<2?2:j<7));
                BusyPlan p{8,1,uint8_t(limit),uint8_t(link)};
                const int got=p.price(unit,jobs,jobs+total,repeats,admitted,8*mb,6*mb);
                assert(got==p.price(unit,jobs,jobs+total,repeats,admitted,6*mb,8*mb));
                int best=0,lowest=1000000;
                for (int k=admitted;k<=std::min(jobs+admitted,limit);++k) {
                    int cpu=0;
                    for (int j=k-admitted;j<jobs;++j) cpu+=unit+42*repeats[j];
                    const int time=std::max(cpu,k?link*10*k+120:0);
                    if (time<lowest) { best=k; lowest=time; }
                }
                assert(got==best);
                ++checks;
            }
    std::printf("PASS wide policy %d checks\n",checks);
}
