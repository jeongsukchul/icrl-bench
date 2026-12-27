// Independent audit: slot mask, node multiplicities, partition by observed successor.
// Test all distinct actions, including wasting a potion on an unchanged stone.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
struct Audit{
    const int *mv,*pay,*col;
    std::unordered_map<uint64_t,int> cache;
    std::unordered_map<uint64_t,uint32_t> ids;
    int v(uint64_t mask, int remaining, uint64_t stones) {
        auto id=ids.emplace(mask,ids.size()).first->second;
        uint64_t key=(stones<<44) | (uint64_t(remaining)<<32) | id;
        auto found=cache.find(key);
        if(found!=cache.end()) return found->second;
        int now=0;
        for(int t=0;t<8;t++) now+=((stones>>(2*t))&3)*std::max(pay[t],0);
        int best=now*__builtin_popcountll(mask);
        int seen=0;
        for(int s=11;s>=0;--s) {
            int c=col[s];
            if(!(remaining>>s&1) || (seen>>c&1)) continue;
            seen|=1<<c;
            for(int t=7;t>=0;--t) {
                if(((stones>>(2*t))&3)==0)continue;
                uint64_t parts[8]={};
                for(uint64_t active=mask;active;active&=active-1) {
                    int i=__builtin_ctzll(active);
                    parts[mv[48*i+6*t+c]]|=1ULL<<i;
                }
                int total=0;
                for(int u=7;u>=0;--u)if(parts[u])
                    total+=v(parts[u],remaining^(1<<s),stones-(1u<<(2*t))+(1u<<(2*u)));
                if(total>best) best=total;
            }
        }
        cache[key]=best;
        return best;
    }
};
extern "C" void audit(const int*m,const int*p,const int*x,const int*c,int n,const uint64_t*sub,int*out){
    Audit a{m,p,c,{},{}};
    uint64_t start=0;
    for(int i=0;i<3;i++)start+=1u<<(2*x[i]);
    for(int i=n-1;i>=0;i--)out[i]=a.v(sub[i],4095,start);
}
