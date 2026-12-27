"""One figure for each split, built from E48 raw arrays."""
from e48_summary import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def draw():
    fig,axes=plt.subplots(2,4,figsize=(15.6,8))
    fig.subplots_adjust(left=.063,right=.98,top=.767,bottom=.115,wspace=.28,hspace=.36)
    palette={'FM':'#242c45','Switch':'#006dcb','Zero':'#c66415','Count':'#8f44ae','Residual':'#008467','Recode':'#7d8a95'}
    for i,sp in enumerate(SPLITS):
        for j,(metric,title) in enumerate([('cumulative_return','Cumulative return'),('mean_cost','Mean cost'),('cumulative_violation','Violation rate (%)'),('resolved','Goal resolved (%)')]):
            ax=axes[i,j]
            if not i:ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=12)
            for m,color in palette.items():
                ax.plot(np.arange(1,21),prefix(m,sp)[metric],color=color,linestyle='--' if m in ('Recode','Zero') else '-',lw=2.4 if m in ('FM','Switch') else 1.75,label=m)
            if not j:ax.set_ylabel(sp,fontsize=15,weight='bold',color='#253650',labelpad=9)
            if i:ax.set_xlabel('Episode',fontsize=10,color='#526074')
            ax.set_xlim(1,20)
            ax.set_xticks([1,5,10,15,20])
            if j==0:ax.set_ylim(bottom=0)
            if j==3:ax.set_ylim(0,100)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(colors='#526074',length=0,pad=6)
            ax.grid(axis='y',color='#dbe3ed',lw=.7)
            ax.spines[:].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=len(handles),loc='upper left',bbox_to_anchor=(.05,.905),frameon=False,fontsize=11,handlelength=3)
    fig.text(.055,.935,'E48   /   Flow matching as goal uncertainty decreases',fontsize=19,weight='bold',color='#21314a')
    fig.text(.055,.024,'Controlled DarkPoint    •    3 model seeds    •    640 tasks per split    •    Cost and violations include all completed episodes through k.',color='#526074',fontsize=10)
    fig.savefig(O/'curves.png',dpi=130)
    plt.close(fig)
if __name__=='__main__':draw()
