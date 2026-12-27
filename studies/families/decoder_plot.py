"""E126 split-specific seed-level comparisons."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from decoder_report import *
font=Path.home()/'.local/share/fonts/rma_presentation/NotoSansCJK-Regular.ttc'
if font.exists():
    fm.fontManager.addfont(font)
    plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'text.color':'#183951',
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#afbfc9',
    'xtick.color':'#365570','ytick.color':'#365570','axes.labelcolor':'#365570'})
def plot(sp):
    colors=['#105ca3','#128071','#b34e09']
    fig,axes=plt.subplots(1,2,figsize=(12,6.3))
    fig.subplots_adjust(top=.73,bottom=.17,left=.13,right=.975,wspace=.41)
    fig.text(.055,.92,'E126   /   '+sp+'   ·   Goal coordinate error just after the first success episode',size=18,weight='bold')
    fig.text(.055,.86,'32 samples were decoded back to the original coordinates from the same public history of ASTEROIDFull. Closer to the left means smaller error.',size=11)
    for ax,e in zip(axes,TASK):
        ax.grid(axis='x',color='#e3eaf0',lw=.8)
        lbl=[]
        for i,v in enumerate(CASES):
            label={'SmallVAE':'Reduced VAE','Std':'Standardized','Raw':'Raw'}.get(v,v)
            lbl.append(label+f'  {width(e,v)}D'+(' *' if not gate(e,v,sp) else ''))
            for hid,h in enumerate(HEADS):
                ds=[cell(e,s,v,h,sp)[1][0] for s in SEEDS]
                y=i+.21*(hid-1)
                ax.plot([min(ds),max(ds)],[y,y],color=colors[hid],alpha=.33,lw=1.5)
                ax.scatter(ds,[y]*3,c=colors[hid],s=18,alpha=.4,lw=0,zorder=2)
                ax.scatter(np.mean(ds),y,c=colors[hid],s=56,marker='D',ec='white',zorder=3,label=h if not i else None)
        ax.set_yticks(np.arange(len(lbl)),lbl)
        ax.set_ylim(6.55,-.55)
        ax.set_xlim(left=0)
        ax.set_title(TASK[e],loc='left',size=14,pad=10)
        ax.set_xlabel('Goal sample MAE')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.84),frameon=False,ncols=3)
    fig.text(.055,.045,'Small dots are training seeds 42·43·44, diamonds are the mean. * Interpretation of this representation is on hold because some seed exceeded the ground-truth context reconstruction baseline.')
    fig.savefig(D/f'comparison-{sp}.png',dpi=132)
    plt.close(fig)
if __name__=='__main__':
    for sp in SPLITS:plot(sp)
