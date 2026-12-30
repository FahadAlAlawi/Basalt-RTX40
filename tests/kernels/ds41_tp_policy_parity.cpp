#include "basalt/core/tp_busy.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>

int main() {
    using namespace basalt::core::tp_busy;
    BusyPlan p;
    assert(!busy().active(16));
    assert(BusyPlan::parse("8 1 12 32",p) && !p.active(7) && p.active(8) && p.active(16));
    for (auto v:{"8 1 12","8 1 12 32 ","8 1 12 32x","0 1 4 0","1 1 4 0","8 3 6 20",
                 "8 1 0 32","8 1 17 32","8 1 4 1","16 1 16 91","4294967304 1 16 10","-1 1 8 20"})
        assert(!BusyPlan::parse(v,p));
    assert(p.at==8 && p.rows==1 && p.fetch==12 && p.link==32);
    constexpr uint64_t mb=1024*1024;
    int checks=0;
    for (int limit:{4,5,6,12,16}) for (int price:{0,10,20,32,60,90})
        for (int jobs=0;jobs<=96;++jobs) for (int extra:{0,2,8})
            for (bool promote:{false,true}) {
                if (!jobs && extra) continue;
                p.fetch=uint8_t(limit);
                p.link=uint8_t(price);
                const int k=p.quota(jobs,jobs+extra,promote,8*mb,6*mb);
                assert(k>=0 && k<=limit && k==p.quota(jobs,jobs+extra,promote,6*mb,8*mb));
                if (price) {
                    assert(k>=int(promote) && k<=jobs+int(promote));
                    assert(k>=p.quota(jobs,jobs+extra,promote,10*mb,8*mb));
                } else assert(k==std::min(limit,(jobs+int(promote)+extra/2)/3));
                ++checks;
            }
    assert(BusyPlan::parse("0 0 0 0",p) && !p.active(16));
    std::printf("PASS writer policy %d checks\n",checks);
}
