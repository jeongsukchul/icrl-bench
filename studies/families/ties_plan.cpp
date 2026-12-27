// E359: sums over feasible mappings. Each tie is over unique (stone state, colour) pairs.
#include "lookahead_plan.cpp"
#include <vector>
struct Totals { double best, uniform, gini; };
struct Pick { int i,c,ambiguity,bit; };
struct Ties: Ranking {
    std::unordered_map<uint64_t,std::unordered_map<int,Totals>> memo_ties;
    Totals solve(uint64_t s,const Triple &x,int p,uint64_t *root=nullptr){
        int n=__builtin_popcountll(s);
        if(n==1){double score=value(s,x,p);return {score,score,score};}
        int key=p*120+index[code(x)];
        auto &cache=memo_ties[s];
        auto saved=cache.find(key);
        if(saved!=cache.end())return saved->second;
        int end=0;
        for(int node:x)end+=std::max(pay[node],0);
        end*=n;
        if(root)root[2]=end+1;
        int high=end,smallest=n*n;
        std::vector<Pick> ties={{-1,-1,n*n,0}};
        for(int i=0;i<3;i++){
            int a=x[i];
            if(i && a==x[i-1])continue;
            for(int c=0;c<6;c++){
                if(!(p/stride[c]%size[c]) || (s&split[a][c][a])==s)continue;
                int q=0,ambiguity=0;
                for(int b=0;b<8;b++)if(uint64_t child=s&split[a][c][b]){
                    Triple y=x;y[i]=b;
                    std::sort(y.begin(),y.end());
                    q+=perfect(child,y,p-stride[c]);
                    int m=__builtin_popcountll(child);
                    ambiguity+=m*m;
                }
                if(root)root[3+6*a+c]=q+1;
                if(q<high)continue;
                if(q>high){high=q;ties.clear();smallest=n*n;}
                ties.push_back({i,c,ambiguity,1+a*6+c});
                smallest=std::min(smallest,ambiguity);
            }
        }
        Totals total{};
        int count=0;
        for(auto t:ties){
            Totals v{};
            if(t.i<0)v.best=v.uniform=v.gini=end;
            else for(int b=0;b<8;b++)if(uint64_t child=s&split[x[t.i]][t.c][b]){
                Triple y=x;y[t.i]=b;
                std::sort(y.begin(),y.end());
                auto branch=solve(child,y,p-stride[t.c]);
                v.best+=branch.best;
                v.uniform+=branch.uniform;
                v.gini+=branch.gini;
            }
            if(root)root[0]|=1ULL<<t.bit;
            total.best=std::max(total.best,v.best);
            total.uniform+=v.uniform;
            if(t.ambiguity==smallest){
                count++;
                total.gini+=v.gini;
                if(root)root[1]|=1ULL<<t.bit;
            }
        }
        total.uniform/=ties.size();
        total.gini/=count;
        cache.emplace(key,total);
        return total;
    }
};
extern "C" void ties_plan(const int*m,const int*r,const int*x,const int*c,double*out,uint64_t *root){
    Ties a{};
    a.pay=r;
    int next=0;
    for(int i=0;i<8;i++)for(int j=i;j<8;j++)for(int k=j;k<8;k++)
        a.index[Plan::code({i,j,k})]=next++;
    for(int u=0;u<48;u++)for(int t=0;t<8;t++)for(int col=0;col<6;col++)
        a.split[t][col][m[48*u+6*t+col]]|=1ULL<<u;
    for(int i=0;i<12;i++)a.size[c[i]]++;
    int inventory=1;
    for(int i=0;i<6;i++){a.stride[i]=inventory; inventory*=++a.size[i];}
    Triple y{x[0],x[1],x[2]};
    std::sort(y.begin(),y.end());
    uint64_t all=(1ULL<<48)-1;
    auto ans=a.solve(all,y,inventory-1,root);
    out[0]=ans.uniform;out[1]=ans.gini;out[2]=ans.best;
    out[3]=a.value(all,y,inventory-1);
}
