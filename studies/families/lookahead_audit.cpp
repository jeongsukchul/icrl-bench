// Independent slot DP. Gather all actions before filtering ties.
#include "fullset_audit.cpp"
#include <vector>
#include <map>
#include <tuple>
struct Branch {
    int slots;
    uint64_t counts, children[8];
    int q,slot;
};
struct Check: Audit {
    std::map<std::tuple<uint64_t,int,uint64_t>,int> save;
    int restrict_value(uint64_t mask,int left,uint64_t x,int *out=nullptr) {
        if(__builtin_popcountll(mask)==1)return v(mask,left,x);
        auto state=std::make_tuple(mask,left,x);
        if(save.count(state))return save.at(state);
        int score=0;
        for(int a=7;a>=0;a--)score+=((x>>(a*2))&3)*std::max(0,pay[a]);
        int stop=score*__builtin_popcountll(mask);
        if(out)out[4]=out[5]=stop;
        std::vector<Branch> actions;
        int top=stop,used=0;
        for(int j=11;j>=0;j--) {
            int color=col[j];
            if(!(left&(1<<j)) || (used&(1<<color)))continue;
            used|=1<<color;
            for(int a=7;a>=0;a--)if((x>>(2*a))&3) {
                Branch z{};
                z.slots=left^(1<<j);
                z.counts=x-(1ULL<<(2*a));
                z.slot=6+12*a+2*color;
                for(int u=47;u>=0;u--)if((mask>>u)&1) {
                    int b=mv[48*u+6*a+color];
                    z.children[b]|=1ULL<<u;
                    z.q+=v(1ULL<<u,z.slots,z.counts+(1ULL<<(2*b)));
                }
                if(z.children[a]==mask)continue;
                top=std::max(top,z.q);
                actions.push_back(z);
            }
        }
        int first=top==stop?stop:0,ans=first;
        for(const auto &z:actions) {
            if(!out && z.q!=top)continue;
            int branch=0,free=0;
            for(int b=7;b>=0;b--)if(z.children[b]) {
                auto next=z.counts+(1ULL<<(2*b));
                if(out)free+=v(z.children[b],z.slots,next);
                if(z.q==top)branch+=restrict_value(z.children[b],z.slots,next);
            }
            if(out){out[z.slot]=z.q;out[z.slot+1]=free;}
            if(z.q==top){ans=std::max(ans,branch);first=std::max(first,free);}
        }
        if(out)out[1]=first;
        save[state]=ans;
        return ans;
    }
};
extern "C" void check_rank(const int*m,const int*r,const int*x,const int*c,int*out) {
    Check a{};
    a.mv=m;a.pay=r;a.col=c;
    uint64_t start=0;
    for(int i=2;i>=0;i--)start+=1ULL<<(2*x[i]);
    uint64_t mask=(1ULL<<48)-1;
    out[3]=0;
    for(int i=47;i>=0;i--)out[3]+=a.v(1ULL<<i,4095,start);
    out[2]=a.v(mask,4095,start);
    out[0]=a.restrict_value(mask,4095,start,out);
}
