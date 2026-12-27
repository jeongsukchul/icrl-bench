// E358. Every value is an integer sum over the still feasible mappings.
// Existing Bayes recursion is used unchanged for unrestricted continuation.
#include "fullset_plan.cpp"
struct Ranking: Plan {
    std::unordered_map<uint64_t,std::unordered_map<int,int16_t>> restricted;
    int perfect(uint64_t mask, const Triple &x, int p) {
        int sum=0;
        while(mask) {
            sum+=value(mask&-mask,x,p);
            mask&=mask-1;
        }
        return sum;
    }
    int best(uint64_t mask,const Triple &x,int p,int *root=nullptr) {
        if((mask&(mask-1))==0)return value(mask,x,p);
        int key=p*120+index[code(x)];
        auto &table=restricted[mask];
        auto hit=table.find(key);
        if(hit!=table.end())return hit->second;
        int end=0;
        for(int a:x)end+=std::max(0,pay[a]);
        end*=__builtin_popcountll(mask);
        int upper=end,choice=end,first=end;
        if(root)root[4]=root[5]=end;
        for(int c=0;c<6;c++)if(p/stride[c]%size[c]) {
            int left=p-stride[c];
            for(int i=0;i<3;i++) {
                int a=x[i];
                if((i&&a==x[i-1]) || (mask&split[a][c][a])==mask)continue;
                int slot=6+2*(6*a+c),clair=0,free=0;
                auto visit=[&](auto fn) {
                    int sum=0;
                    for(int b=0;b<8;b++)if(uint64_t child=mask&split[a][c][b]) {
                        Triple y=x;
                        y[i]=b;
                        std::sort(y.begin(),y.end());
                        sum+=fn(child,y,left);
                    }
                    return sum;
                };
                clair=visit([&](auto m,auto y,int l){return perfect(m,y,l);});
                if(root) {
                    free=visit([&](auto m,auto y,int l){return value(m,y,l);});
                    root[slot]=clair;
                    root[slot+1]=free;
                }
                if(clair<upper)continue;
                if(clair>upper){choice=first=0;upper=clair;}
                first=std::max(first,free);
                if(choice==upper)continue;
                int v=visit([&](auto m,auto y,int l){return best(m,y,l);});
                choice=std::max(choice,v);
            }
        }
        if(root)root[1]=first;
        table.emplace(key,choice);
        return choice;
    }
};
extern "C" void solve_rank(const int*m,const int*r,const int*x,const int*c,int*out){
    Ranking a{};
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
    out[0]=a.best(all,y,inventory-1,out);
    out[2]=a.value(all,y,inventory-1);
    out[3]=a.perfect(all,y,inventory-1);
}
