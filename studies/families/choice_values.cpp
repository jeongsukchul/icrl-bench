// Use the E177 solver on the successor of every legal command.
#include "official_teacher.cpp"
extern "C" void values(int batch, const int *moves, const int *pay, const int *pots,
                       const int *states, int *result) {
    for(int b=0;b<batch;++b) {
        Solver sol{moves+48*b,pay+8*b,pots+12*b,{}};
        for(int t=0;t<20;++t) {
            const int *s=states+15*(20*b+t);
            int stones=0,mask=0;
            for(int i=0;i<3;++i) if(s[i]<8) stones|=(s[i]+1)<<(4*i);
            for(int j=0;j<12;++j) if(s[3+j]) mask|=1<<j;
            int *q=result+40*(20*b+t);
            q[0]=sol.best(stones,mask,19-t)>>6;
            for(int i=0;i<3;++i) {
                if(s[i]==8) continue;
                int rest=stones&~(15<<(4*i));
                q[1+13*i]=sol.pay[s[i]]+(sol.best(rest,mask,19-t)>>6);
                for(int j=0;j<12;++j) if(s[3+j]) {
                    int next=sol.moves[6*s[i]+sol.pots[j]];
                    q[2+13*i+j]=sol.best(rest|((next+1)<<(4*i)),mask^(1<<j),19-t)>>6;
                }
            }
        }
    }
}
