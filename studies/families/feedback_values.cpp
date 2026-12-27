// Each query has its own hypothetical chemistry. Reuse the E177 exact inventory solver.
#include "official_teacher.cpp"
extern "C" void plan(int n, const int* table, const int* ids, const int* pay,
                    const int* colours, const int* states, const int* times, int* values) {
    #pragma omp parallel for num_threads(5) schedule(dynamic,64)
    for (int b=0;b<n;++b) {
        const int* pots=colours+12*b;
        Solver sol{table+48*ids[b],pay,pots,{}};
        int left=19-times[b];
        int stones=0,mask=0;
        const int* x=states+3*b;
        for(int i=0;i<3;++i) if(x[i]<8) stones|=(x[i]+1)<<(4*i);
        for(int j=0;j<12;++j) if(pots[j]<6) mask|=1<<j;
        int* q=values+40*b;
        q[0]=sol.best(stones,mask,left)>>6;
        for(int i=0;i<3;++i) if(x[i]<8) {
            int rest=stones&~(15<<(4*i));
            q[1+13*i]=pay[x[i]]+(sol.best(rest,mask,left)>>6);
            for(int j=0;j<12;++j) if(mask&(1<<j)) {
                int next=sol.moves[6*x[i]+pots[j]];
                q[2+13*i+j]=sol.best(rest|((next+1)<<(4*i)),mask^(1<<j),left)>>6;
            }
        }
    }
}
