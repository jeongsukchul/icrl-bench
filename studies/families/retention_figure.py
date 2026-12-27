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
defs=['goal y of the first success','xy location of the first success','one rule row confirmed first','first reward location','previous success code extended one episode','reach position of the first subgoal']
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
            label(.046,.933,'Which estimators improve when success information is retained?',navy,True,21)
            label(.046,.901,'Re-estimate every episode → retain success information     |     Dots are cumulative Return differences, lines are per-task 95% intervals, and the vertical line is 0. The horizontal range differs per task.',gray,sz=9.5)
            for x,l in [(.052,'Estimator'),(.240,'Cumulative Return'),(.486,'Mean Cost'),(.643,'Episode violation rate (%)'),(.744,'Δ Return'),(.87,'95% interval')]:
                label(x,.873,l,gray,True,9,ha='left' if x==.052 else 'center')
            for i,chunk in enumerate(re.split(r'\n## (?=E[0-9]+ )',text)[1:]):
                y=.848-i*.131
                meta=chunk.splitlines()[1]
                eval_id,n,k,h=re.search(r'evaluation (\d+), ID·OOD (\d+) each, K=(\d+) H=(\d+)',meta).groups()
                nseed=meta.split(']')[0].count(',')+1
                table=parse(chunk.split('### '+sp+'\n')[1].split('###')[0].split('As a post-hoc diagnostic')[0])
                fig.add_artist(Rectangle((.04,y-.013),.92,.026,transform=fig.transFigure,facecolor='#EAF1F5',edgecolor='none',zorder=-1))
                label(.052,y,chunk.split(' · ')[0],navy,True,10)
                label(.258,y,defs[i],gray,sz=9)
                label(.948,y,f'evaluation {eval_id}    /    {n} tasks    /    K {k}    /    H {h}    /    {nseed} seeds',gray,sz=9,ha='right')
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
            label(.046,.05,'With the shared history kept, tasks were resampled 4,000 times after averaging over training seeds. Alchemy was grouped in units of 48 rules.',gray,sz=9)
            label(.046,.032,'Training seeds 42·43·44. E131·134·135 are interim aggregates. Environments without cost and budget are marked with —. Post-hoc comparison, before multiple-comparison correction.',gray,sz=9)
            label(.95,.032,str(num)+' / 2',teal,True,9,'right')
            pdf.savefig(fig)
            plt.close(fig)
