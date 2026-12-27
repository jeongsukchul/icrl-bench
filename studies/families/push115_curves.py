"""Plot per-episode adaptation from paired stored trials, no evaluation."""
from control_checks_report import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname=str(Path.home()/'.local/share/fonts/rma_presentation/NotoSansCJK-Regular.ttc'))
fig,axes=plt.subplots(2,2,figsize=(11,6.7),sharex=True,sharey='row')
colors={'ASTEROIDFull':'#b44f33','ExpertApproach':'#69778a','Relative':'#007569','Balanced':'#b98926','Hierarchy':'#5352b2','BCFM':'#4581c3'}
names={'ASTEROIDFull':'ASTEROID','ExpertApproach':'Approach·descent assist','Relative':'Relative position','Balanced':'Stage balance','Hierarchy':'Goal estimation + BC','BCFM':'BC + FM'}
p=out(115)
for j,sp in enumerate(SPLITS):
    for m,col in colors.items():
        ds=[read(115,s,m,sp) for s in SEEDS]
        for i,field in enumerate(['success','reward']):
            ax=axes[i,j]
            v=np.stack([d[field] for d in ds]).mean(1)
            v=100*v if i==0 else v.cumsum(1)
            ax.plot(np.arange(1,11),v.mean(0),color=col,ls='--' if m in ('ExpertApproach','BCFM') else '-',label=names[m],marker='o',ms=3.4,lw=2)
    axes[0,j].set_title(sp,loc='left',fontsize=13,fontweight='bold')
    axes[0,j].set_ylim(-3,103)
    axes[1,j].set_ylim(-300,50000)
    axes[1,j].set_xlabel('Episode',fontproperties=font)
    for ax in axes[:,j]:
        ax.set_xticks(np.arange(1,11))
        ax.grid(axis='y',color='#dde5ee')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=5)
axes[0,0].set_ylabel('Episode success rate (%)',fontproperties=font)
axes[1,0].set_ylabel('Cumulative Return',fontproperties=font)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=6,loc='lower center',frameon=False,prop=font)
fig.suptitle('Meta-World Push   /   mean over 50 tasks × 3 seeds',fontproperties=font,fontsize=15)
fig.tight_layout(rect=[0,.07,1,.98])
fig.savefig(p/'progress.png',dpi=120)
