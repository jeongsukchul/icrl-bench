"""Three complementary diagnostics from paired data. No charts use a combined ID/OOD mean."""
import csv
import numpy as np
from evidence import REPORT, METHODS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot():
    with open(REPORT/'e05_curve.csv') as f:
        rows=list(csv.DictReader(f))
    colors=['#3067b1','#96802b','#c44e52','#087a65']
    labels=['Gaussian','GMM1','GMM4','FM']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                         'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#9aa7b4'})
    fig,axes=plt.subplots(2,4,figsize=(13.5,6.6),sharex=True,sharey='col')
    for i,sp in enumerate(('ID','OOD')):
        for j,(metric,name) in enumerate([('mse','Sample MSE'),('R','Return'),('C','Cost'),('V','Budget violations (%)')]):
            ax=axes[i,j]
            for method,label,col in zip(METHODS,labels,colors):
                vals=[float(r[metric]) for r in rows if r['split']==sp and r['method']==method]
                ax.plot(range(1,21),vals,color=col,lw=2,label=label)
            if not i:ax.set_title(name,fontweight='bold',pad=10)
            if not j:ax.set_ylabel(sp,fontweight='bold',labelpad=12)
            ax.set_xlim(1,20);ax.set_xticks([1,5,10,15,20]);ax.grid(axis='y',alpha=.23);ax.set_ylim(bottom=0)
    fig.suptitle("Do lower sample errors translate into safer adaptation?",x=.06,ha='left',fontsize=17,fontweight='bold',y=.98)
    fig.text(.06,.90,"E05   /   Each estimator follows its own trajectory. Each point averages 5 models and 256 tasks per split.",color='#43536a')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',ncol=4,frameon=False,bbox_to_anchor=(.98,.99))
    fig.text(.5,.065,'Episode',ha='center',fontweight='bold')
    fig.text(.06,.02,'Evaluation seed 2026121911   /   K = 20, H = 75, history retained across resets   /   Cost and violations apply to each episode.',color='#43536a',fontsize=9)
    fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.15,hspace=.16,wspace=.24)
    fig.savefig(REPORT/'adaptation.png',dpi=150)
    plt.close(fig)
    if not (REPORT/'cross.csv').exists():return
    with open(REPORT/'cross.csv') as f:
        cross=list(csv.DictReader(f))
    if len(cross)!=3200:return
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.9))
    for ax,field,title in zip(axes,['energy','corrected_mean_mse','variance'],['Energy score','Mean error (MSE)','Sample variance']):
        grid=np.zeros((4,4))
        for i,m in enumerate(METHODS):
            for j,n in enumerate(METHODS):
                grid[i,j]=np.mean([float(r[field]) for r in cross if r['split']=='OOD' and int(r['k'])>=16 and r['source']==m and r['estimator']==n])
        ax.imshow(grid,cmap='Blues',vmin=grid.min()-(grid.max()-grid.min())*.08)
        for (i,j),v in np.ndenumerate(grid):
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>grid.min()+.53*np.ptp(grid) else '#142c46',fontweight='bold')
        ax.set_xticks(range(4),labels,rotation=22,ha='right');ax.set_yticks(range(4),labels)
        ax.set_title(title,pad=11,fontweight='bold');ax.tick_params(length=0)
    fig.suptitle('Same public history, different estimators',ha='left',x=.05,y=.98,fontsize=16,fontweight='bold')
    fig.text(.05,.875,'Rows are history sources. Columns are estimators. OOD episodes 16–20, 64 fresh samples per history, 5 seeds, 256 tasks.',color='#43536a')
    fig.text(.05,.02,'E07   /   Lower energy and MSE are better. Lower variance alone does not establish better inference.',color='#43536a',fontsize=9)
    fig.subplots_adjust(left=.08,right=.99,wspace=.38,top=.78,bottom=.17)
    fig.savefig(REPORT/'matrix.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':plot()
