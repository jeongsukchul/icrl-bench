"""Two-page paired retention comparisons from the verified, frozen summary."""
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from retention_comparison import HEADS, PATH
fonts=Path.home()/'.local/share/fonts/rma_presentation'
regular,bold=[FontProperties(fname=fonts/f'NotoSansCJK-{a}.ttc') for a in ('Regular','Bold')]
navy='#162C43';gray='#495F76'; teal='#007767'; red='#B24426'
defs=['첫 성공의 목표 y','첫 성공의 위치 xy','처음 확인한 규칙 한 행','첫 보상 위치','직전 성공 코드 한 회차 연장','첫 하위 목표의 도달 위치']
def label(x,y,s,c=navy,b=False,sz=10,ha='left'):
    fig.text(x,y,s,color=c,ha=ha,va='center',fontproperties=bold if b else regular,fontsize=sz)
def pair(a,b,j):
    if a[j]=='—':return '—'
    fmt='.3f' if j==1 and float(a[j])<1 else '.2f'
    return f'{float(a[j]):{fmt}} → {float(b[j]):{fmt}}'
def parse(table):
    return {t.split('|')[1]:t.split('|')[2:-1] for t in table.splitlines() if t.startswith('|')}
if __name__=='__main__':
    text=(PATH/'README.md').read_text()
    with PdfPages(PATH/'retention.pdf') as pdf:
        for num,sp in enumerate(('OOD','ID'),1):
            fig=plt.figure(figsize=(11,13))
            label(.046,.968,f'ICRL    /    E130–135       •       {sp}',teal,True,11)
            label(.046,.933,'성공 정보를 유지하면 어떤 추정기가 개선되는가?',navy,True,21)
            label(.046,.901,'매 회차 재추정 → 성공 정보 유지     |     점은 누적 Return 차이, 선은 과제별 95% 구간, 수직선은 0입니다. 가로축 범위는 과제마다 다릅니다.',gray,sz=9.5)
            for x,l in [(.052,'추정기'),(.240,'누적 Return'),(.486,'평균 Cost'),(.643,'회차 위반율 (%)'),(.744,'Δ Return'),(.87,'95% 구간')]:
                label(x,.873,l,gray,True,9,ha='left' if x==.052 else 'center')
            for i,chunk in enumerate(re.split(r'\n## (?=E[0-9]+ )',text)[1:]):
                y=.848-i*.131
                meta=chunk.splitlines()[1]
                eval_id,n,k,h=re.search(r'평가 (\d+), ID·OOD 각 (\d+)개, K=(\d+) H=(\d+)',meta).groups()
                nseed=meta.split(']')[0].count(',')+1
                table=parse(chunk.split('### '+sp+'\n')[1].split('###')[0].split('사후 진단으로')[0])
                fig.add_artist(Rectangle((.04,y-.013),.92,.026,transform=fig.transFigure,facecolor='#EAF1F5',edgecolor='none',zorder=-1))
                label(.052,y,chunk.split(' · ')[0],navy,True,10)
                label(.258,y,defs[i],gray,sz=9)
                label(.948,y,f'평가 {eval_id}    /    {n}개    /    K {k}    /    H {h}    /    {nseed}시드',gray,sz=9,ha='right')
                bounds=[[float(v) for v in table[t][1][1:-1].split(',')] for t in HEADS]
                ax=fig.add_axes([.806,y-.108,.14,.09])
                ax.set_ylim(3.5,-.5)
                ax.axvline(0,color='#96A8B8',lw=1,ls='--')
                for j,t in enumerate(HEADS):
                    yp=y-.02925-j*.0225
                    a,b=[table[arm+t][0].split(' / ') for arm in ('Base','First')]
                    delta=float(table[t][0].split()[0])
                    lo,hi=bounds[j]
                    c=teal if lo>0 else red if hi<0 else gray
                    label(.052,yp,t,navy,True,10)
                    for ix,x in enumerate((.240,.486,.643)):
                        label(x,yp,pair(a,b,ix),gray,sz=9.8,ha='center')
                    label(.744,yp,f'{delta:+.3f}' if abs(delta)<100 else f'{delta:+.1f}',c,True,9.8,'center')
                    ax.plot([lo,hi],[j,j],color=c,lw=1.6)
                    ax.plot(delta,j,'o',color=c,ms=5)
                ax.set_axis_off()
            label(.046,.05,'공통 이력을 유지하며 학습 시드 평균 후 과제 단위로 4,000회 재표집했습니다. Alchemy는 48개 규칙 단위로 묶었습니다.',gray,sz=9)
            label(.046,.032,'학습 시드 42·43·44. E131·134·135는 중간 집계입니다. 비용과 예산이 없는 환경은 —로 표시했습니다. 사후 비교이며 다중 비교 보정 전입니다.',gray,sz=9)
            label(.95,.032,str(num)+' / 2',teal,True,9,'right')
            pdf.savefig(fig)
            plt.close(fig)
