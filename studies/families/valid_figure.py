"""Plots from the verified paired contrasts and public 20-episode curves."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from valid_spec import D, SPLITS, BLOCKS, label, np

INK='#152b41'
MUTED='#546778'
COLORS=['#197360','#bd5025','#375cb8']
ROOT_FONT=Path.home()/'.local/share/fonts/rma_presentation'
FONT=[FontProperties(fname=ROOT_FONT/('NotoSansCJK-'+w+'.ttc')) for w in ('Regular','Bold')]
AX=['Cumulative Return','Mean Cost','Episode violation rate']
SETTINGS=['RawAllMax','ValidAllMax','ValidNLL','ValidRobust']


def text(fig,x,y,txt,size=11,bold=False,color=INK,**kw):
    fig.text(x,y,txt,fontproperties=FONT[int(bold)],fontsize=size,color=color,**kw)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=MUTED,labelsize=9)
    ax.set_axisbelow(True)


def figures(results,primary,metrics):
    fig,axes=plt.subplots(1,3,figsize=(13.2,8.8))
    fig.subplots_adjust(left=.209,right=.98,bottom=.10,top=.79,wspace=.12)
    text(fig,.037,.95,'DARKPOINT     /     E160                                            ID  •  OOD',11,True,MUTED)
    text(fig,.036,.897,'20-episode performance difference by map correction and scoring change',23,True)
    text(fig,.037,.854,'Markers are the three-seed mean, lines the paired-resampling 98.33% interval. The mean of four conditions is the primary contrast; individual conditions are exploratory results.',11,False,MUTED)
    colors=['#315a9f','#b84625']
    for j,(ax,k) in enumerate(zip(axes,[0,2,3])):
        style(ax)
        ax.set_ylim(17.2,-1.4)
        ax.set_yticks([])
        ax.grid(axis='x',lw=.7,color='#e2e8ee')
        ax.axvline(0,color='#748394',lw=1.1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title('Δ'+AX[j]+['   ↑','   ↓','  (%p)  ↓'][j],fontproperties=FONT[1],fontsize=12,color=INK,pad=8)
        for i,(a,b) in enumerate(primary):
            for q,pre in enumerate(['']+[label(*v) for v in BLOCKS]):
                y=6*i+q+.7
                if not q:
                    ax.axhspan(y-.48,y+.48,color='#edf3f7',zorder=-1)
                    if j==0:
                        title=['Map correction  ·  AllMax fixed','Cumulative NLL − AllMax  ·  after correction','Robust − AllMax  ·  after correction'][i]
                        ax.text(-.707,y-1,title,transform=ax.get_yaxis_transform(),fontproperties=FONT[1],fontsize=10.8,color=INK,va='center')
                if j==0:
                    title='Mean of four conditions' if not q else f'{BLOCKS[q-1][0]}   N={BLOCKS[q-1][1]}'
                    ax.text(-.055,y,title,transform=ax.get_yaxis_transform(),fontproperties=FONT[int(not q)],fontsize=10.4,color=INK,ha='right',va='center')
                for sp,c,shift in zip(SPLITS,colors,[-.156,.156]):
                    mean,lo,hi,_=results[sp,pre+a+' − '+pre+b]
                    ax.plot([lo[k],hi[k]],[y+shift]*2,color=c,lw=1.7 if not q else 1.1)
                    ax.plot(mean[k],y+shift,'D' if not q else 'o',color=c,ms=5 if not q else 4)
    for i,sp in enumerate(SPLITS):
        text(fig,.835+i*.066,.905,'● '+sp,12,True,colors[i])
    text(fig,.037,.037,'Training seeds 42·43·44    /    evaluation 2026123159    /    256 common maps per split    /    K=20, H=75    /    history retained across episodes',10,False,MUTED)
    fig.savefig(D/'contrasts.png',dpi=165)
    plt.close(fig)
    for sp in SPLITS:
        fig,axes=plt.subplots(4,3,figsize=(13.2,10.8))
        fig.subplots_adjust(left=.16,right=.97,bottom=.10,top=.792,wspace=.21,hspace=.33)
        text(fig,.04,.94,f'DarkPoint   /   {sp}      cumulative performance by episode',23,True)
        text(fig,.04,.902,'Each scoring method was run for 20 consecutive episodes. Cost and violation rate were computed over all episodes complete up to that episode.',11,False,MUTED)
        cols=[MUTED,*COLORS]
        names=['Raw · AllMax','Valid · AllMax','Valid · NLL','Valid · Robust']
        lines=[Line2D([],[],lw=2.3,color=c,ls='--' if not i else '-') for i,c in enumerate(cols)]
        fig.legend(lines,names,loc='upper center',bbox_to_anchor=(.54,.89),ncol=4,frameon=False,fontsize=11)
        for j,k in enumerate([3,5,6]):
            arrays=np.array([[metrics[sp+label(m,n)+s]['episodes'] for s in SETTINGS] for m,n in BLOCKS])[...,k]
            for i,(m,n) in enumerate(BLOCKS):
                ax=axes[i,j]
                style(ax)
                if i==0:ax.set_title(AX[j]+(' (%)' if j==2 else ''),fontproperties=FONT[1],color=INK,fontsize=12,pad=9)
                if not j:ax.text(-.22,.5,f'{m}\nN={n}',transform=ax.transAxes,va='center',ha='right',fontsize=11,weight='bold',color=INK)
                ax.grid(color='#e4ebef',lw=.8)
                for u,(arr,c) in enumerate(zip(arrays[i],cols)):
                    ax.plot(np.arange(1,21),arr,lw=1.9,ls='--' if not u else '-',color=c)
                ax.set_xticks([1,5,10,15,20])
                ax.set_xlim(1,20)
                ax.set_ylim(0 if j==0 else arrays.min()*.94,arrays.max()*1.06)
                ax.yaxis.set_major_locator(MaxNLocator(5))
        text(fig,.04,.04,'Training seeds 42·43·44    /    evaluation 2026123159    /    256 maps    /    K=20, H=75    /    history retained across episodes    /    horizontal axis is episode',10,False,MUTED)
        fig.savefig(D/f'curves_{sp}.png',dpi=150)
        plt.close(fig)
