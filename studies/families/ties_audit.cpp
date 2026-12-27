// Independent check: bitmask inventory, stone multiplicities, posterior means.
// Score information by the number of ordered pairs of distinct responses.
#include "fullset_audit.cpp"
#include <array>
#include <tuple>
#include <map>
#include <vector>
using Averages=std::array<long double,3>;
struct Option {
    int left,bit,rank,separated;
    uint64_t remove,part[8];
};
struct TieAudit: Audit {
    std::map<std::tuple<uint64_t,int,uint64_t>,Averages> saved;
    Averages solve(uint64_t s,int slots,uint64_t x,uint64_t* root=nullptr){
        auto key=std::make_tuple(s,slots,x);
        auto it=saved.find(key);
        if(it!=saved.end())return it->second;
        int n=__builtin_popcountll(s);
        if(n==1){long double t=v(s,slots,x);return {t,t,t};}
        int end=0;
        for(int t=7;t>=0;t--)end+=std::max(0,pay[t])*int(x>>(2*t)&3);
        Option stop{};stop.rank=end*n;
        std::vector<Option> available{stop};
        int used=0;
        for(int j=11;j>=0;j--){
            int color=col[j];
            if(!(slots>>j&1) || (used>>color&1))continue;
            used|=1<<color;
            for(int t=7;t>=0;t--)if(x>>(2*t)&3){
                Option z{};
                z.bit=1+6*t+color;
                z.left=slots^(1<<j);
                z.remove=x-(1ULL<<(2*t));
                for(int w=47;w>=0;w--)if(s>>w&1){
                    int u=mv[48*w+6*t+color];
                    z.rank+=v(1ULL<<w,z.left,z.remove+(1ULL<<(2*u)));
                    z.part[u]|=1ULL<<w;
                }
                if(z.part[t]==s)continue;
                for(auto group:z.part)
                    z.separated+=__builtin_popcountll(group)*__builtin_popcountll(s^group);
                available.push_back(z);
            }
        }
        if(root)for(const auto &z:available)root[2+z.bit]=z.rank+1;
        int highest=0,info=0;
        for(const auto& z:available)highest=std::max(highest,z.rank);
        for(const auto& z:available)if(z.rank==highest)info=std::max(info,z.separated);
        int num=0,filtered=0;
        Averages ans{};
        for(const auto& z:available)if(z.rank==highest){
            Averages avg{};
            if(!z.bit)avg.fill(end);
            else for(int b=7;b>=0;b--)if(z.part[b]){
                auto child=solve(z.part[b],z.left,z.remove+(1ULL<<(2*b)));
                long double p=__builtin_popcountll(z.part[b])/(long double)n;
                for(int k=0;k<3;k++)avg[k]+=child[k]*p;
            }
            ans[0]+=(avg[0]-ans[0])/(++num);
            ans[2]=std::max(ans[2],avg[2]);
            if(root)root[0]|=1ULL<<z.bit;
            if(z.separated==info){
                ans[1]+=(avg[1]-ans[1])/(++filtered);
                if(root)root[1]|=1ULL<<z.bit;
            }
        }
        saved[key]=ans;
        return ans;
    }
};
extern "C" void ties_audit(const int*m,const int*r,const int*x,const int*c,double*out,uint64_t*root){
    TieAudit a{};a.mv=m;a.pay=r;a.col=c;
    uint64_t initial=0,mask=(1ULL<<48)-1;
    for(int i=2;i>=0;i--)initial+=1ULL<<(2*x[i]);
    auto avg=a.solve(mask,4095,initial,root);
    for(int k=0;k<3;k++)out[k]=avg[k]*48;
    out[3]=a.v(mask,4095,initial);
}
