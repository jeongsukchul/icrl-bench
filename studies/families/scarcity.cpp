// Same solver for privileged scoring and for public replay, with disjoint inputs.
#include "official_teacher.cpp"
extern "C" void scarcity(int n, const int* moves,const int* pay,const int* pots,
                         const int* starts,int* out) {
    for (int b=0; b<n; ++b) {
        Solver sol{moves+48*b,pay+8*b,pots+12*b,{}};
        int st=0, full=(1<<12)-1;
        const int* x=starts+3*b;
        for(int i=0;i<3;++i) st|=(1+x[i])<<(4*i);
        int* q=out+92*b;
        int* freeq=q+40;
        int* cost=q+80;
        q[0]=freeq[0]=sol.best(st,full,19)>>6;
        for(int j=0;j<12;++j)
            cost[j]=q[0]-(sol.best(st,full^(1<<j),19)>>6);
        for(int i=0;i<3;++i) {
            int rest=st&~(15<<(4*i)), a=1+i*13;
            q[a]=freeq[a]=sol.pay[x[i]]+(sol.best(rest,full,19)>>6);
            for(int j=0;j<12;++j) {
                int m=sol.moves[6*x[i]+sol.pots[j]];
                int next=rest|((m+1)<<(4*i));
                q[a+1+j]=sol.best(next,full^(1<<j),19)>>6;
                freeq[a+1+j]=sol.best(next,full,19)>>6;
            }
        }
    }
}
