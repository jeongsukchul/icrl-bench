"""E211 static scientific figure, generated from the validated summary matrix."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import numpy as np
from cross_success import E, METHODS, SPLITS, out

def figure():
    root=out(E)
    entries=[row.split('|')[1:-1] for row in (root/'summary.md').read_text().splitlines()[2:]]
    values={(sp,d,m):list(map(float,x)) for sp,d,m,*x in entries}
    assert len(values)==72
    fonts=Path.home()/'.local/share/fonts/rma_presentation'
    reg=FontProperties(fname=fonts/'NotoSansCJK-Regular.ttc')
    bold=FontProperties(fname=fonts/'NotoSansCJK-Bold.ttc')
    cmap=LinearSegmentedColormap.from_list('rates',['#f0f5fa','#a1dacf','#308689','#153961'])
    fig,axes=plt.subplots(2,2,figsize=(14.6,10.2))
    fig.subplots_adjust(left=.109,right=.986,top=.784,bottom=.104,hspace=.52,wspace=.32)
    fig.text(.027,.951,'E211     /     HIDDENROUTE                                     K 20    ·    H 75                                          3 SEEDS     ×     256 TASKS PER SPLIT',color='#1c736d',fontsize=11,weight='bold')
    fig.text(.025,.898,'Who must have produced the history up to the first success for success to recur?',fontproperties=bold,fontsize=22,color='#132e42')
    fig.text(.026,.863,'Rows are history collectors, columns are follow-up policies. Each row compares the same tasks. Unit is %.',fontproperties=reg,fontsize=13,color='#405365')
    for col,sp in enumerate(SPLITS):
        for row,(index,label) in enumerate([(9,'Episode right after the first success'),(6,'All remaining episodes after the first success')]):
            ax=axes[row,col]
            grid=np.array([[values[sp,d,m][index] for m in METHODS] for d in METHODS])
            ax.imshow(grid,aspect='auto',vmin=0,vmax=75,cmap=cmap)
            ax.set_xticks(range(6),METHODS)
            labels=[f'{d}   {int(values[sp,d,d][4])}' for d in METHODS]
            ax.set_yticks(range(6),labels)
            ax.xaxis.tick_top()
            ax.tick_params(length=0,pad=7,labelsize=10,colors='#223b50')
            ax.set_xticks(np.arange(.5,5.5),minor=True)
            ax.set_yticks(np.arange(.5,5.5),minor=True)
            ax.grid(which='minor',color='white',linewidth=2)
            ax.tick_params(which='minor',length=0)
            ax.set_title(sp+'    /    '+label,loc='left',fontproperties=bold,pad=13,fontsize=14,color='#163248')
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i,j in np.ndindex(grid.shape):
                color='#102d40' if grid[i,j]<43 else 'white'
                ax.text(j,i,f'{grid[i,j]:.1f}',color=color,ha='center',va='center',
                        weight='bold' if grid[i,j]==max(grid[i]) else 'normal',fontsize=12.5)
                if i==j:
                    ax.plot(j-.32,i-.24,'o',color=color,ms=3)
    fig.text(.026,.052,'●  own history     /     bold values are the best per row     /     the number next to a row name is the three-seed total of tasks solved within 19 episodes',fontproperties=reg,fontsize=11,color='#304859')
    fig.text(.026,.023,'[mixed · includes heuristic] Switches to the follow-up policy when the first success episode ends. The lower two tables are weighted by the number of remaining episodes.',fontproperties=reg,fontsize=10.5,color='#445867')
    fig.savefig(root/'success_matrix.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':
    figure()
