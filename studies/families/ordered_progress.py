"""E114 ordered goal survival curves, using already verified arrays."""
from control_checks_report import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname=str(Path.home()/'.local/share/fonts/rma_presentation/NotoSansCJK-Regular.ttc'))
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
colors={'FM1Full':'#8a99ae','TruthFM':'#9b58b4','TrainCurrent':'#007569','TrainTruth':'#de6b29','Expert':'#34425e'}
names={'FM1Full':'FM','TruthFM':'Truth injected into FM','TrainTruth':'Retrained with full truth','TrainCurrent':'Retrained with current truth','Expert':'Expert'}
d=out(114)
doc=['# E114 · Reach rate by goal order','',
'![Sequential reach rate](progress.png)','',
'Each number is the fraction (%) of all episodes that reached up to that position in the order. A next goal can be reached only when the previous goals succeeded in the same episode. The 10th column is the completion rate. The 3 seeds and K=3 episodes are averaged equally. Independence between counts is not assumed. Cost and budget undefined. [All episodes](episodes.md) · [Primary contrast](../E114.md)','',
'|Split|Method|Seed|'+'|'.join(map(str,range(1,11)))+'|','|---|---|---|'+'---:|'*10]
for ax,sp in zip(axes,SPLITS):
    for m in settings(114)[4]:
        a=np.stack([read(114,s,m,sp)['progress'] for s in SEEDS])
        x=np.arange(1,11)
        vals=100*(a[...,None]>=x).mean((1,2))
        np.testing.assert_allclose(vals.sum(1)/100,a.mean((1,2)))
        for s,v in zip(['mean',*SEEDS],[vals.mean(0),*vals]):
            doc.append(f'|{sp}|{m}|{s}|'+''.join(f'{num:.3f}|' for num in v))
        if m in colors:
            ax.plot(x,vals.mean(0),color=colors[m],ls='--' if m in ('Expert','TruthFM') else '-',label=names[m],marker='o',ms=4,lw=2.2)
    ax.set_title(sp,loc='left',fontsize=13,fontweight='bold')
    ax.set_xticks(x)
    ax.set_ylim(-3,105)
    ax.set_xlabel('Goal order',fontproperties=font)
    ax.grid(axis='y',color='#dde5ee')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6)
axes[0].set_ylabel('Episodes reaching up to that goal (%)',fontproperties=font)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False,prop=font)
fig.suptitle('Reacher10   /   Sequential reach rate by how the truth is passed to the policy',fontproperties=font,fontsize=15)
fig.tight_layout(rect=[0,.10,1,.97])
fig.savefig(d/'progress.png',dpi=125)
(d/'goals.md').write_text('\n'.join(doc)+'\n')
