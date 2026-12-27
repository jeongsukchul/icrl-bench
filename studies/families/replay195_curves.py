"""Display the fixed-history comparison as linked pairs and the ten online trials."""
import numpy as np
from parity_spec import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def draw():
    d=out(195)
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),gridspec_kw={'width_ratios':[1,1.25]})
    fig.subplots_adjust(left=.095,right=.975,bottom=.105,top=.807,wspace=.25,hspace=.45)
    bg='#fbfbf9';ink='#142b3e'
    fig.patch.set_facecolor(bg)
    fig.text(.04,.936,'Symbolic Alchemy   /   Same student histories',fontsize=20,color=ink,weight='bold')
    fig.text(.04,.891,'E195   ·   3 training seeds   ·   128 tasks per split   ·   10 trials of 20 decisions   ·   12,800 labels per model',color='#455e71',fontsize=11)
    colors=['#7C5B9B','#147D70','#BC5A24','#2366B6']
    labels=methods(195)
    entries=[Line2D([0],[0],marker='o',lw=2,color=c,label=l) for l,c in zip(labels,colors)]
    entries.append(Line2D([0],[0],color='#59646d',ls='--',label='ASTEROID'))
    fig.legend(handles=entries,loc='upper right',bbox_to_anchor=(.985,.885),ncol=5,frameon=False,fontsize=9)
    def values(i,m,sp):
        ys=[]
        for s in SEEDS:
            with np.load(raw(i,s,m,sp)) as a:ys.append(a['reward'].mean(0))
        return np.stack(ys)
    for row,sp in enumerate(splits(195)):
        l,r=axes[row]
        for ax in [l,r]:
            ax.set_facecolor(bg)
            ax.spines[['top','right','left']].set_visible(False)
            ax.spines['bottom'].set_color('#acb7bd')
            ax.tick_params(colors=ink,length=0,pad=6)
            ax.set_axisbelow(True)
        l.set_title(f'{sp}   /   Cumulative return',color=ink,loc='left',fontweight='bold',pad=9)
        r.set_title(f'{sp}   /   Return by trial',color=ink,loc='left',fontweight='bold',pad=9)
        l.grid(axis='x',alpha=.18);r.grid(axis='y',alpha=.18)
        l.set_yticks(range(4),labels)
        l.set_ylim(3.6,-.55)
        l.set_xlabel('○  Fixed histories      ●  ASTEROID histories',color=ink,labelpad=9)
        r.set_xlabel('Trial',color=ink,labelpad=9)
        r.set_xticks(np.arange(1,11))
        base=values(177,'ASTEROID',sp).mean(0)
        l.axvline(base.sum(),ls='--',lw=1,color='#59646d')
        r.plot(range(1,11),base,ls='--',lw=1.5,color='#59646d')
        for y,(m,c) in enumerate(zip(labels,colors)):
            old=values(177,m,sp).sum(1).mean()
            v=values(195,m,sp).mean(0)
            cur=v.sum()
            l.plot([old,cur],[y,y],lw=2,color=c)
            l.scatter(old,y,edgecolors=c,facecolors=bg,s=66,zorder=4,lw=1.8)
            l.scatter(cur,y,color=c,s=56,zorder=5)
            r.plot(range(1,11),v,color=c,marker='o',ms=4,lw=1.75)
        l.margins(x=.1);r.margins(x=.035,y=.11)
    fig.text(.04,.018,'Episode means across matched tasks. The score axis differs by split. Evaluation uses each policy’s own actions and retained history.',color='#455e71',fontsize=9)
    fig.savefig(d/'comparison.png',dpi=155,facecolor=bg)
if __name__=='__main__':draw()
