"""E161 plot rendering uses the paired results and verified public summaries."""
from valid_figure import plt, text, style, Line2D, FONT, INK, MUTED, MaxNLocator
from rank_spec import D, BLOCKS, SPLITS, RULES, label, np

COLORS=['#466484','#bc4a20','#148170']
FOOT='학습 시드 42·43·44    /    평가 2026123161    /    분할별 공통 지도 256개    /    K=20, H=75    /    회차 간 이력 유지'

def figures(metrics,results):
    fig,axes=plt.subplots(2,3,figsize=(13,9))
    fig.subplots_adjust(top=.806,bottom=.094,left=.185,right=.976,hspace=.31,wspace=.19)
    text(fig,.046,.928,'DarkPoint    /    같은 후보에서 채점 규칙을 바꾼 효과',21,True)
    text(fig,.046,.878,'점은 평균 차이, 선은 98.33% 대응 재표집 구간입니다. 분포·후보 수별 비교는 탐색 결과입니다.',11,False,MUTED)
    for u,sp in enumerate(SPLITS):text(fig,.805+.075*u,.93,'● '+sp,12,True,COLORS[u])
    for i,target in enumerate(('AllMax','MinMax')):
        for j,ix in enumerate((0,2,3)):
            ax=axes[i,j]
            style(ax)
            ax.axvline(0,color='#698396',lw=1)
            ax.grid(axis='x',color='#e3eaef')
            ax.set_ylim(9.6,-.6)
            ax.set_yticks([])
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(['Δ 누적 Return ↑','Δ 평균 Cost ↓','Δ 회차 위반율 (%p) ↓'][j],fontproperties=FONT[1],fontsize=12,color=INK,pad=10)
            if not j:ax.text(-.56,1.055,'NLL − '+target,weight='bold',color=INK,fontsize=11,transform=ax.transAxes)
            for q,(m,n) in enumerate(BLOCKS):
                if (q//2)%2==0:ax.axhspan(q-.5,q+.5,color='#f1f5f7',zorder=-1)
                if not j:ax.text(-.035,q,f'{m}   N={n}',ha='right',va='center',color=INK,transform=ax.get_yaxis_transform(),fontsize=9.7)
                for sp,c,dy in zip(SPLITS,COLORS,[-.16,.16]):
                    avg,lo,hi,_=results[sp,label(m,n,'Valid','NLL'),label(m,n,'Valid',target)]
                    ax.plot([lo[ix],hi[ix]],[q+dy]*2,color=c,lw=1.15)
                    ax.plot(avg[ix],q+dy,'o',color=c,ms=4)
    text(fig,.046,.033,FOOT,10,False,MUTED)
    fig.savefig(D/'contrasts.png',dpi=155)
    plt.close(fig)
    for sp in SPLITS:
        fig,axes=plt.subplots(10,3,figsize=(13.2,19.4))
        fig.subplots_adjust(left=.152,right=.973,bottom=.052,top=.888,wspace=.19,hspace=.34)
        text(fig,.04,.96,f'DarkPoint    /    {sp}    /    회차별 적응 곡선',21,True)
        text(fig,.04,.934,'세 채점 규칙으로 독립 주행한 결과입니다. 각 열은 모든 분포와 후보 수에서 같은 축을 사용합니다.',11,False,MUTED)
        fig.legend([Line2D([],[],color=c,lw=2.5) for c in COLORS],RULES,loc='upper center',bbox_to_anchor=(.55,.93),ncol=3,frameon=False)
        for j,idx in enumerate((3,5,6)):
            series=np.array([[metrics[sp+label(m,n,'Valid',r)]['episodes'] for r in RULES] for m,n in BLOCKS])[...,idx]
            for i,(m,n) in enumerate(BLOCKS):
                ax=axes[i,j]
                style(ax)
                if i==0:ax.set_title(['누적 Return','평균 Cost','회차 위반율 (%)'][j],fontproperties=FONT[1],fontsize=12,color=INK,pad=11)
                if not j:ax.text(-.18,.5,f'{m}\nN={n}',transform=ax.transAxes,va='center',ha='right',weight='bold',fontsize=11,color=INK)
                for a,c in zip(series[i],COLORS):ax.plot(np.arange(1,21),a,lw=1.8,color=c)
                ax.set_xticks([1,5,10,15,20])
                ax.set_xlim(1,20)
                ax.set_ylim(0 if not j else series.min()*.94,series.max()*1.06)
                ax.grid(lw=.7,color='#e4ebef')
                ax.yaxis.set_major_locator(MaxNLocator(4))
        text(fig,.04,.021,FOOT+'    /    가로축은 회차',10,False,MUTED)
        fig.savefig(D/f'{sp}.png',dpi=145)
        plt.close(fig)
