"""Plot the registered comparisons, with the same scale across the two splits."""
import sys
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from config_next import ROOT, SPLITS, read, sha
from tables import read_rows

def panel(title,subtitle,h=6.6):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                        'axes.spines.bottom':False,'text.color':'#192c40','xtick.color':'#48596a',
                        'ytick.color':'#48596a','axes.labelcolor':'#48596a','axes.titlecolor':'#192c40'})
    f=plt.figure(figsize=(12.8,h),dpi=130)
    f.text(.046,.933,title,size=17,weight='bold')
    f.text(.046,.882,subtitle,size=10.6,color='#47596d')
    return f

def diagnostic(path):
    rows=read_rows(path/'contrasts.csv')
    f=panel('E19   /   Does the inferred code improve goal prediction?',
            'First decisions in episodes 2–5, prior to discovery. Positive values indicate lower MSE. Bars show paired 95% task intervals.',5.2)
    labels=['h + z   vs   h','h + z   vs   h + donor z','z   vs   constant','h   vs   constant']
    pairs=[('hz','h'),('hz','h_donor'),('z','constant'),('h','constant')]
    axes=f.subplots(1,2,sharex=True,sharey=True)
    f.subplots_adjust(left=.21,right=.965,top=.74,bottom=.24,wspace=.15)
    for ax,sp in zip(axes,SPLITS):
        ax.set_title(sp,loc='left',weight='bold',size=13)
        ax.axvline(0,c='#9dacbb',lw=1)
        ax.set_yticks([3,2,1,0],labels)
        ax.set_ylim(-.45,3.5)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',color='#e7edf1')
        ax.set_axisbelow(True)
        ax.set_xlabel('Reduction in goal MSE (%)',labelpad=10)
        for tag,dy,col in [('goal',.115,'#126dba'),('raw',-.115,'#c66014')]:
            for i,(a,b) in enumerate(pairs):
                row=next(d for d in rows if (d['arm'],d['base'],d['student'],d['split'])==(a,b,tag,sp))
                mu,lo,hi=[float(row[k]) for k in ('delta','low','high')]
                ax.errorbar(mu,3-i+dy,xerr=[[mu-lo],[hi-mu]],fmt='o',color=col,capsize=3,
                            label=tag.title() if i==0 else None)
    f.legend(*axes[1].get_legend_handles_labels(),ncol=2,loc='lower right',bbox_to_anchor=(.97,.035),frameon=False)
    f.text(.046,.065,'3 Student seeds   /   256 shared tasks per split   /   Fixed ridge probes   /   Constant = development mean',size=9)
    return f

def adaptation(path):
    rows=read_rows(path/'curves.csv')
    f=panel('E20   /   Choosing an estimator after episode five',
            'Gate uses Gaussian after a discovery and FM otherwise. All methods start with the same five Gaussian episodes.',7.1)
    axes=f.subplots(2,3,sharex=True,sharey='col')
    f.subplots_adjust(left=.09,right=.97,top=.765,bottom=.14,wspace=.22,hspace=.24)
    methods=[('GG','Always G','#627084','-'),('GF','Switch to FM','#d86a18','-'),
            ('SpreadG','Rescaled G','#7b49aa','-'),('RandomRate','Same-rate random','#23313b','--'),
            ('Gate','Gate','#007e73','-')]
    for row,sp in enumerate(SPLITS):
        for col,(key,label) in enumerate([('cumulative_return','Cumulative return'),('mean_cost','Mean episode cost'),('cumulative_violation','Episodes over budget (%)')]):
            ax=axes[row,col]
            if not row:ax.set_title(label,weight='bold',loc='left',size=11)
            if not col:ax.set_ylabel(sp,size=13,weight='bold',labelpad=16)
            if row:ax.set_xlabel('Episode')
            ax.tick_params(length=0,pad=5)
            ax.grid(axis='y',c='#e2e8ef')
            ax.set_axisbelow(True)
            ax.set_xticks([1,5,10,15,20])
            ax.set_xlim(1,20)
            ax.axvspan(1,5.5,color='#eef2f7')
            ax.yaxis.set_major_locator(MaxNLocator(5))
            for m,name,color,style in methods:
                y=[float(r[key]) for r in rows if (r['split'],r['seed'],r['method'])==(sp,'mean',m)]
                assert len(y)==20
                ax.plot(np.arange(1,21),y,lw=2.5 if m=='Gate' else 1.55,label=name,linestyle=style,color=color)
    f.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='upper left',bbox_to_anchor=(.038,.868),frameon=False)
    f.text(.046,.026,'5 frozen pairs   /   512 shared tasks per split   /   H = 75   /   History retained, budget restored each episode   /   Shading marks the common prefix.',size=9)
    return f

if __name__=='__main__':
    exp=sys.argv[1]
    folder=ROOT/'reports'/exp
    v=read(folder/'verified.json')
    for k in ('contrasts.csv','curves.csv'):assert sha(folder/k)==v['tables'][k]
    fig={'E19':diagnostic,'E20':adaptation}[exp](folder)
    fig.savefig(folder/'summary.png')
    plt.close(fig)
