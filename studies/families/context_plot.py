"""Draw E124 diagnostics from verified arrays. Each point is one seed average."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
from context_report import D,avg,cell,SEEDS,HEADS,np
from pathlib import Path
font=Path.home()/'.local/share/fonts/rma_presentation/NotoSansCJK-Regular.ttc'
if font.exists():
    fontManager.addfont(font)
    plt.rcParams['font.family']=FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'text.color':'#142b43','axes.labelcolor':'#355371','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bbc9d6','xtick.color':'#355371','ytick.color':'#355371'})
C=['#007a79','#cb6729','#7052bd','#214565','#9c424a','#64788a','#637729']
names=['Gaussian','GMM4','FM','Mixed','β = 0.5','β = 1','MSE']
arms=[*HEADS,'Mixed','Beta05','Beta10','MSE']
def title(fig,t,subtitle):
    fig.text(.06,.94,t,fontsize=20,weight='bold')
    fig.text(.06,.875,subtitle,fontsize=11,color='#47607b')
def scatter(sp):
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.8))
    fig.subplots_adjust(left=.09,right=.96,top=.78,bottom=.25,wspace=.30)
    title(fig,'HiddenRoute    /    Estimation accuracy of goal and corridor',f'E124    ·    {sp}    ·    Just after the first-success episode of ASTEROIDFull    ·    7 conditions trained on the same corridor one-hot and goal y')
    for j,ax in enumerate(axes):
        ax.grid(color='#e1ebf2',zorder=0)
        for i,h in enumerate(arms):
            data=np.asarray([[t['mae'] if j==0 else t['mask_delta'],100*t['gate_acc']] for t in [cell(81,s,'Full',h,sp)[1] for s in SEEDS]])
            ax.scatter(*data.T,s=26,color=C[i],alpha=.35,lw=0,zorder=2)
            ax.scatter(*data.mean(0),s=120,marker='D',color=C[i],ec='white',lw=1.3,zorder=3,label=names[i])
        ax.set(xlabel=['Goal sample MAE  (lower is more accurate)','Increase in goal MAE when the success reward is masked'][j],ylabel='Corridor accuracy (%)')
        ax.set_ylim(-3,105)
        if j:ax.axvline(0,color='#8496a7',ls='--',lw=1)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.087),ncols=7,frameon=False,handletextpad=.3,columnspacing=1.6)
    fig.text(.06,.04,'Small dots are training seeds 42·43·44 and diamonds are the three-seed mean. Reward masking shows input dependence and does not measure control performance.',fontsize=10)
    fig.savefig(D/f'route-{sp}.png',dpi=145)
    plt.close(fig)
def matrix(sp):
    fig,axes=plt.subplots(1,2,figsize=(12.2,5.9))
    fig.subplots_adjust(left=.149,right=.96,top=.72,bottom=.17,wspace=.55)
    title(fig,'Goal error by estimation target',f'E124    ·    {sp}    ·    ASTEROIDFull    ·    Sample MAE just after the first-success episode    ·    Within the same task, brighter means smaller error.')
    for ax,e,t,vs,labels in [
      (axes[0],81,'HiddenRoute',['Goal','Scalar','Full','Gain','Teacher'],['Goal y','+ corridor number','+ corridor one-hot','+ one-hot and gain','Teacher z (8)']),
      (axes[1],80,'DarkPoint',['Goal','Two','Four','Full','Teacher'],['Goal xy','+ 2 hazards','+ 4 hazards','+ 8 hazards','Teacher z (32)'])]:
        a=np.array([[avg(e,v,h,sp)[1][0] for h in HEADS] for v in vs])
        ax.imshow(a,cmap='Blues',aspect='auto',vmin=0,vmax=a.max()*1.07)
        ax.set_xticks(range(3),HEADS); ax.set_yticks(range(5),labels)
        ax.xaxis.tick_top()
        ax.set_title(t,loc='left',pad=14,fontsize=14)
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():spine.set_visible(False)
        for (i,j),x in np.ndenumerate(a):
            ax.text(j,i,f'{x:.4f}',ha='center',va='center',color='white' if x>a.max()*.62 else '#142b43',fontsize=13)
    fig.text(.06,.055,'Per-seed means are weighted equally. A + marks information estimated together with the goal. The Teacher conditions also include the step of recovering coordinates from z.',fontsize=10)
    fig.savefig(D/f'context-{sp}.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    for split in ('ID','OOD'):
        scatter(split)
        matrix(split)
