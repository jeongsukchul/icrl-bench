"""Adaptation curves and within-source return differences for the registered comparison."""
import sys
from event_spec import *
from event_report import pooled
from valid_figure import plt,text,style,FONT,INK,MUTED,Line2D,np
def plot(i):
    d=out(i)
    task,b,k,h=TASKS[ENV[i]][:4]
    colors=['#4B65C9','#008169','#5E6777','#BA5029']
    fig,axs=plt.subplots(2,3,figsize=(14,8.2),gridspec_kw={'width_ratios':[1,1,1.08]})
    fig.subplots_adjust(left=.07,right=.95,top=.795,bottom=.119,wspace=.42,hspace=.49)
    text(fig,.045,.94,f'E{i}    /    {task}     •     최대 단일 NLL과 누적 NLL',20,True)
    text(fig,.045,.892,'왼쪽 두 그래프는 다섯 분포와 두 후보 수를 같은 비중으로 평균했습니다. 오른쪽은 같은 분포·후보 수 안에서의 비교입니다.',11,color=MUTED)
    names=['MaxNLL','SumNLL',*DIRECT]
    handles=[Line2D([],[],color=c,lw=2.3,ls='--' if ix>1 else '-') for ix,c in enumerate(colors)]
    fig.legend(handles,names,ncol=4,bbox_to_anchor=(.355,.87),loc='upper center',frameon=False)
    t=np.arange(1,k+1)
    contrasts=[]
    for idx,sp in enumerate(SPLITS):
        v={m:[] for m in METHODS}
        for s in SEEDS:
            with np.load(d/f's{s}/metrics.npz') as f:
                for m in METHODS:v[m].append(f[sp+m].mean(0))
        v={m:np.array(a).mean(0) for m,a in v.items()}
        pooled(v)
        for j,(col,header) in enumerate(((2,'누적 Return'),(1,'회차 성공률 (%)'))):
            ax=axs[idx,j]
            style(ax)
            for a,m in enumerate(names):
                ax.plot(t,v[m][:,col],color=colors[a],lw=2,ls='--' if a>1 else '-')
            ax.grid(axis='y',color='#e2e7ec')
            ax.set_title(sp+'    '+header,fontproperties=FONT[1],color=INK,loc='left',pad=9)
            ax.set_xticks([1,*range(k//5,k+1,k//5)])
            ax.set_xlabel('Episode',color=MUTED,size=9)
            ax.set_xlim(1,k)
            ax.set_ylim(bottom=0)
        ax=axs[idx,2]
        style(ax)
        ax.set_title(sp+'    누적 − 최대 단일   ΔReturn',fontproperties=FONT[1],color=INK,loc='left',pad=9)
        for n,off,c in [(4,-.16,'#8D9BAB'),(64,.16,INK)]:
            diff=np.array([v[label(m,n,'SumNLL')][-1,2]-v[label(m,n,'MaxNLL')][-1,2] for m in SOURCES])
            contrasts.extend(diff)
            ax.barh(np.arange(5)+off,diff,height=.29,color=c,label='N = '+str(n))
        ax.axvline(0,color=MUTED,lw=.7)
        ax.set_yticks(np.arange(5),SOURCES);ax.invert_yaxis()
        ax.grid(axis='x',color='#e2e7ec')
    axs[0,2].legend(loc='lower right',bbox_to_anchor=(1,1.1),frameon=False,ncol=2)
    for ax in axs[:,2]:
        ax.set_xlim(min(0,min(contrasts))*1.1,max(0,max(contrasts))*1.1)
    text(fig,.045,.035,f'학습 42·43·44    /    평가 {ES[i]}    /    분할별 {b:,}개    /    K={k}, H={2 if i==162 else h}    /    이력 유지    /    비용·위반율 해당 없음    /    막대는 기술 통계',10,color=MUTED)
    fig.savefig(d/'adaptation.png',dpi=155)
if __name__=='__main__':plot(int(sys.argv[1]))
