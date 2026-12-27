// Optimal return for the remaining inventory in one known chemistry trial.
// Each stone's operations commute with the others, apart from shared inventory.
// Process stones in slot order. Discarding a stone in the plan costs no time.
#include <algorithm>
#include <cstdint>
#include <unordered_map>
struct Solver {
    const int *moves, *pay, *pots;
    std::unordered_map<int,int> memo;
    int best(int stones, int mask, int t) {
        if (!t || !stones) return 0;
        t=std::min(t,3+__builtin_popcount((unsigned)mask));
        int key=(stones<<17)|(mask<<5)|t;
        auto it=memo.find(key);
        if (it!=memo.end()) return it->second;
        int slot=__builtin_ctz((unsigned)stones)/4;
        int shift=4*slot;
        int node=((stones>>shift)&15)-1;
        int rest=stones&~(15<<shift);
        int val=best(rest,mask,t)>>6, act=0;
        int submit=pay[node]+(best(rest,mask,t-1)>>6);
        if (submit>val || (submit==val && pay[node]>0)) {
            val=submit;
            act=1+13*slot;
        }
        int seen=0;
        for (int j=0;j<12 && val<45;++j) {
            if (!(mask&(1<<j)) || (seen&(1<<pots[j]))) continue;
            seen|=1<<pots[j];
            int nxt=moves[node*6+pots[j]];
            if (nxt==node) continue;
            int v=best(rest|((nxt+1)<<shift),mask^(1<<j),t-1)>>6;
            if (v>val) {val=v; act=2+13*slot+j;}
        }
        if (!act) act=best(rest,mask,t)&63;
        return memo[key]=(val<<6)|act;
    }
};
extern "C" void labels(int n, int h, const int *moves, const int *pay,
                       const int *pots, const int *states, int *out) {
    for(int b=0;b<n;++b) {
        Solver sol{moves+48*b,pay+8*b,pots+12*b,{}};
        for(int t=0;t<h;++t) {
            const int *s=states+15*(b*h+t);
            int stones=0,mask=0;
            for(int i=0;i<3;++i) if(s[i]<8) stones|=(s[i]+1)<<(4*i);
            for(int j=0;j<12;++j) if(s[3+j]) mask|=1<<j;
            out[b*h+t]=sol.best(stones,mask,20-t);
        }
    }
}
