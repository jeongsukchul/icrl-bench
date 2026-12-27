// Integer sum of rewards over a uniform support. Belief changes only on public feedback.
#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
using Triple=std::array<int,3>;
struct Plan {
    const int *pay;
    int split[8][6][8]={};
    int index[512]={}, stride[6]={}, size[6]={};
    int worlds[256]={};
    std::vector<int16_t> memo;
    static int code(const Triple &x) {return 64*x[0]+8*x[1]+x[2];}
    int value(int s,const Triple &x,int p) {
        int16_t &saved=memo[(p*120+index[code(x)])*256+s];
        if (saved>=0) return saved;
        int best=0;
        for (int v:x) best+=std::max(pay[v],0);
        best*=worlds[s];
        for(int c=0;c<6 && best<45*worlds[s];++c) {
            if(!(p/stride[c]%size[c])) continue;
            for(int i=0;i<3;++i) {
                int a=x[i];
                if(i && x[i-1]==a) continue;
                if((split[a][c][a]&s)==s) continue;
                int sum=0;
                for(int b=0;b<8;++b) {
                    int child=s&split[a][c][b];
                    if(!child) continue;
                    Triple y=x;
                    y[i]=b;
                    std::sort(y.begin(),y.end());
                    sum+=value(child,y,p-stride[c]);
                }
                best=std::max(best,sum);
            }
        }
        return saved=best;
    }
};
extern "C" void adaptive(const int* moves,const int* pay,const int* stones,
                         const int* pots,int n,const int* masks,int* out) {
    Plan p{};
    p.pay=pay;
    for(int s=1;s<256;++s) p.worlds[s]=__builtin_popcount(s);
    int ix=0;
    for(int a=0;a<8;++a)for(int b=a;b<8;++b)for(int c=b;c<8;++c)
        p.index[Plan::code({a,b,c})]=ix++;
    for(int j=0;j<8;++j)for(int a=0;a<8;++a)for(int c=0;c<6;++c)
        p.split[a][c][moves[48*j+6*a+c]]|=1<<j;
    for(int j=0;j<12;++j) ++p.size[pots[j]];
    int count=1;
    for(int i=0;i<6;++i) {p.stride[i]=count; count*=++p.size[i];}
    p.memo.assign(count*120*256,-1);
    Triple x{stones[0],stones[1],stones[2]};
    std::sort(x.begin(),x.end());
    for(int i=0;i<n;++i)out[i]=p.value(masks[i],x,count-1);
}
