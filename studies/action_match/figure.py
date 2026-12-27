"""E22 overview from verified tables. Line bands are intentionally omitted for readability."""
from settings import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tables import read_rows
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager

def figure():
    assert read(REPORT/'independent.json')['checked']
    rows=read_rows(REPORT/'curves.csv')
    ratios=read_rows(REPORT/'checks.csv')
    colors={'GG':'#6d7d91','GateFM':'#006ca6','ActionG':'#bd5716','HeadG':'#038569'}
    titles=('Cumulative return','Mean cost','Episode violations (%)','First-action variance ratio')
    fig,axes=plt.subplots(2,4,figsize=(13.8,6.3))
    fig.subplots_adjust(left=.064,right=.978,bottom=.16,top=.80,hspace=.42,wspace=.32)
    fig.text(.034,.934,'DarkPoint   /   Action variance and adaptation',weight='bold',color='#192d42',fontsize=17)
    fig.text(.034,.89,'Frozen Goal Teacher     •     5 policy seeds     •     512 tasks per split     •     20 episodes',fontsize=10,color='#4b647d')
    fig.legend(handles=[Line2D([0],[0],color=colors[m],linewidth=2.6,label=m) for m in METHODS],
               loc='upper right',bbox_to_anchor=(.984,.971),ncol=4,frameon=False,fontsize=10)
    for row,split in enumerate(SPLITS):
        for j,ax in enumerate(axes[row]):
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#e2e8ed',lw=.75)
            ax.spines[['top','right','left']].set_visible(False)
            ax.spines['bottom'].set_color('#bcc6d0')
            ax.tick_params(axis='both',length=0,colors='#456377',pad=5,labelsize=8.7)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if row==0:ax.set_title(titles[j],fontsize=11,weight='bold',loc='left',pad=12,color='#162b3c')
            if j==0:ax.set_ylabel(split,fontsize=12,color='#1e3c56',weight='bold',labelpad=8)
            if j<3:
                key=('cumulative_return','mean_cost','cumulative_violation')[j]
                ax.axvspan(1,5.5,color='#eff3f7')
                ax.axvline(5.5,color='#99a9b8',lw=.9,ls=':')
                for m in METHODS:
                    data=[item for item in rows if item['seed']=='mean' and item['method']==m and item['split']==split]
                    ax.plot([int(r['k']) for r in data],[float(r[key]) for r in data],lw=2.1,color=colors[m])
                ax.set_xticks([1,5,10,15,20])
                ax.set_xlim(1,20.1)
                if j==0:ax.set_ylim(bottom=0)
                if row==1:ax.set_xlabel('Episode',fontsize=9,color='#395469')
            else:
                ax.axhspan(.90,1.10,color='#e7f3ed')
                ax.axhline(1,lw=1,ls='--',color='#657896')
                for m in METHODS[2:]:
                    data=[d for d in ratios if d['split']==split and d['method']==m and d['seed']!='pooled']
                    ax.plot(SEEDS,[float(d['ratio']) for d in data],marker='o',ms=5,lw=1.5,color=colors[m])
                ax.set_ylim(min(.845,ax.get_ylim()[0]),1.126)
                ax.set_xticks(SEEDS)
                if row==1:ax.set_xlabel('Policy seed',fontsize=9,color='#395469')
    fig.text(.034,.035,'Gray shows the common Gaussian prefix. The right panel compares the summed conditional variances of each control to FM on matched histories. Green marks 0.9–1.1.',size=9,color='#486177')
    fig.savefig(REPORT/'summary.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':figure()
