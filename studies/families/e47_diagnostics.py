"""Secondary checks. Post-treatment strata describe visited states, not causal effects."""
from e47_summary import *
def breakdown():
    rows=[]
    for sp in SPLIT:
        ix=(np.arange(320)//32%2)==SPLIT.index(sp)
        for a,m in product(ARMS,MODES):
            data=np.stack([load(a,s)[0][MODES.index(m),ix] for s in SEEDS])
            budget=load(a,42)[1][ix][None,:,None,None]
            r,c,t,amb,before,after=np.moveaxis(data,-1,0)
            singleton=(before+1)&before==0
            count=np.array([bin(i+1).count('1') for i in range(15)])[before]
            assert not amb[singleton].any()
            # For the same episode and matching true sign, singleton Exact must reproduce Teacher,
            # apart from rare backend float rounding. Do not condition Teacher at t=0 on a future outcome.
            if m=='Exact':
                oracle=np.stack([load(a,s)[0][0,ix] for s in SEEDS])
                paired=np.any(data[...,:3]!=oracle[...,:3],axis=-1)
                print(sp,a,'singleton mismatches',paired[singleton].sum(),singleton.sum())
            for name,mask in [('all',count>0),('known',singleton),('ambiguous',~singleton)]+[(str(k),count==k) for k in (2,3,4)]:
                n=int(mask.sum())
                if not n:continue
                rows.append(dict(split=sp,arm=a,method=m,prior=name,episodes=n,share=mask.mean(),
                    mean_return=r[mask].mean(),mean_cost=c[mask].mean(),episode_violation=100*(c>budget)[mask].mean(),
                    mean_length=t[mask].mean(),ambiguous_steps=amb[mask].mean(),
                    early_success=(r[mask]*(t[mask]<=25)).mean(),late_success=(r[mask]*(t[mask]>25)).mean()))
    write_csv('prior.csv',rows)
def figure():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axs=plt.subplots(2,3,figsize=(13.4,7.35))
    fig.subplots_adjust(top=.79,left=.084,bottom=.13,right=.975,wspace=.235,hspace=.30)
    blue='#155d91'
    fig.text(.035,.944,'DarkPoint   /   20-episode adaptation',weight='bold',fontsize=19,color='#15293d')
    fig.text(.966,.944,'E47     •     3 training seeds     •     640 tasks per split',ha='right',fontsize=10,color='#51657b')
    xx=np.arange(1,21)
    for i,sp in enumerate(SPLIT):
        for j,(metric,title) in enumerate([('cumulative_return','Cumulative return'),('mean_cost','Mean cost per episode'),('cumulative_violation','Episodes over budget (%)')]):
            ax=axs[i,j]
            if i==0:ax.set_title(title,weight='bold',fontsize=11,color='#15293d',loc='left',pad=13)
            for a,color in [('Original','#4b5260'),('BC',blue),('Multi','#ce5400'),('Local','#078263')]:
                for m in ('Teacher','FM'):
                    y=prefix(a,m,sp)[metric]
                    ax.plot(xx,y,color=color,linewidth=2 if m=='FM' else 1.65,linestyle='-' if m=='FM' else (0,(3,2)),label=a+' '+m)
            if not j:ax.set_ylabel(sp,fontsize=13,weight='bold',color='#15293d')
            if i:ax.set_xlabel('Episode',color='#51657b')
            ax.set_xlim(1,20)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_xticks([1,5,10,15,20])
            ax.tick_params(length=0,pad=7,labelsize=9,colors='#51657b')
            ax.grid(axis='y',color='#dbe3ea',lw=.8)
            ax.spines[:].set_visible(False)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,bbox_to_anchor=(.5,.922),loc='upper center',fontsize=9,handlelength=3)
    fig.text(.975,.022,'Solid: FM Student      Dashed: privileged Teacher      |      All curves use the same evaluation worlds.',ha='right',fontsize=9,color='#51657b')
    fig.savefig(O/'curves.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    breakdown()
    figure()
