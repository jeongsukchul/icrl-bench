"""E114 ordered goal survival curves, using already verified arrays."""
from control_checks_report import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname=str(Path.home()/'.local/share/fonts/rma_presentation/NotoSansCJK-Regular.ttc'))
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
colors={'FM1Full':'#8a99ae','TruthFM':'#9b58b4','TrainCurrent':'#007569','TrainTruth':'#de6b29','Expert':'#34425e'}
names={'FM1Full':'FM','TruthFM':'FM에 정답 주입','TrainTruth':'전체 정답 재학습','TrainCurrent':'현재 정답 재학습','Expert':'전문가'}
d=out(114)
doc=['# E114 · 목표 순서별 도달률','',
'![순차 도달률](progress.png)','',
'각 숫자는 해당 순번까지 도달한 전체 회차의 비율(%)이다. 같은 회차에서 앞 목표에 성공한 경우 다음 목표에 도달할 수 있다. 10번째 열은 완주율이다. 3시드와 K=3회차를 동등하게 평균한다. 횟수 간 독립성을 가정하지 않는다. 비용·예산 미정의. [전 회차](episodes.md) · [주대조](../E114.md)','',
'|분할|방법|시드|'+'|'.join(map(str,range(1,11)))+'|','|---|---|---|'+'---:|'*10]
for ax,sp in zip(axes,SPLITS):
    for m in settings(114)[4]:
        a=np.stack([read(114,s,m,sp)['progress'] for s in SEEDS])
        x=np.arange(1,11)
        vals=100*(a[...,None]>=x).mean((1,2))
        np.testing.assert_allclose(vals.sum(1)/100,a.mean((1,2)))
        for s,v in zip(['평균',*SEEDS],[vals.mean(0),*vals]):
            doc.append(f'|{sp}|{m}|{s}|'+''.join(f'{num:.3f}|' for num in v))
        if m in colors:
            ax.plot(x,vals.mean(0),color=colors[m],ls='--' if m in ('Expert','TruthFM') else '-',label=names[m],marker='o',ms=4,lw=2.2)
    ax.set_title(sp,loc='left',fontsize=13,fontweight='bold')
    ax.set_xticks(x)
    ax.set_ylim(-3,105)
    ax.set_xlabel('목표 순번',fontproperties=font)
    ax.grid(axis='y',color='#dde5ee')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6)
axes[0].set_ylabel('해당 목표까지 도달한 회차 (%)',fontproperties=font)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False,prop=font)
fig.suptitle('Reacher10   /   정답을 정책에 전달하는 방식에 따른 순차 도달률',fontproperties=font,fontsize=15)
fig.tight_layout(rect=[0,.10,1,.97])
fig.savefig(d/'progress.png',dpi=125)
(d/'goals.md').write_text('\n'.join(doc)+'\n')
