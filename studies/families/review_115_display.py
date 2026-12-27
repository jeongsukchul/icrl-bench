"""Tables and curves for the exploratory E115 synthesis, from verified public summary files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from audit_cross_task import f, D
from review_115 import METHODS

def draw():
    cols = [('cumR','Cumulative return'),('meanC','Mean cost'),('meanV','Episode violations (%)')]
    models = [('DPTFull','DPT','#50677e','--'),('ASTEROIDFull','ASTEROID','#8c70b0',':'),
              ('AdaptPoint','Point','#919b7f','-.'),('AdaptGaussian','Gaussian','#c05a12','-'),('AdaptFM','FM','#007d7a','-')]
    df = pd.read_csv(D/'episodes.csv').query('seed=="mean"')
    fig, axes = plt.subplots(4,3,figsize=(12,9), sharex=True)
    fig.subplots_adjust(left=.158,top=.84,bottom=.091,right=.977,wspace=.21,hspace=.27)
    fig.text(.033,.952,'How the gap changes over 20 episodes',weight='bold',fontsize=19,color='#152f44')
    fig.text(.033,.913,'DPT and ASTEROID predict actions directly. Point, Gaussian and FM use the same Adapt controller per seed.',fontsize=11,color='#4e6072')
    fig.legend(handles=[Line2D([0],[0],color=c,lw=2,ls=ls,label=name) for m,name,c,ls in models],
               ncol=5,loc='upper left',bbox_to_anchor=(.026,.908),frameon=False)
    for i,(task,split) in enumerate([('HiddenRoute','ID'),('HiddenRoute','OOD'),('DarkPoint','ID'),('DarkPoint','OOD')]):
        for j,(field,title) in enumerate(cols):
            ax = axes[i,j]
            for m,name,c,ls in models:
                row = df[(df.task==task)&(df.split==split)&(df.method==m)].sort_values('episode')
                assert len(row)==20
                ax.plot(row.episode,row[field],color=c,ls=ls,lw=2.15 if ls=='-' else 1.55)
            if not j:
                ax.text(-.14,.5,task+'\n'+split,transform=ax.transAxes,ha='right',va='center',weight='bold',color='#15354a')
            if not i:
                ax.set_title(title,fontsize=12,weight='bold',pad=6,color='#18354a')
            ax.set_xlim(1,20)
            ax.set_xticks([1,5,10,15,20])
            ax.set_ylim(0,[[6.4,.95,95],[8,22,33]][i//2][j])
            ax.spines[:].set_visible(False)
            ax.grid(axis='y',color='#e3e9ef')
            ax.tick_params(length=0,pad=3,colors='#465567',labelsize=9)
    fig.text(.033,.022,'Episode k on the horizontal axis   /   Metrics through k   /   3 training seeds, 256 tasks per split   /   H = 75   /   History retained, budget reset each episode',fontsize=9,color='#475969')
    fig.savefig(D/'review115_curves.png',dpi=165)
    plt.close(fig)

def export():
    df = pd.read_csv(D/'scores.csv').query('seed=="mean"')
    gaps = pd.read_csv(D/'review115_contrasts.csv')
    rows = ['# E80–112 · comparison within the same controller','',
            'The 14 methods used in the post-hoc synthesis up to E115. Training seeds 42·43·44. 924 split files with hashes and paired worlds checked. N of each split is the number of evaluation rows per seed, and the three seeds share the same tasks. The added FMStudent and Truth diagnostic rows are quoted from the existing verification table. Full history kept, episode budget restored. Alchemy has H=2 including the automatic submission, and one decision is recorded.',
            '', '[All episodes and seeds](episodes.csv) of every method · [contrasts and intervals](review115_contrasts.csv) · [view existing evaluations](viewer.html) · [W&B](http://127.0.0.1:8080/sukchul/icrl-bench)', '',
            'Δ is the FM−Gaussian cumulative Return. The interaction is the Δ under Adapt minus the Δ of BC. Each interval is a post-hoc 95% range from cross-resampling seeds and tasks, with no multiple-comparison correction. Pre-registered verdicts follow each original text. Different training procedures and task difficulties are kept distinct.']
    for i,e in f.ENV.items():
        task,n,k,h,*_ = f.TASKS[e]
        rows += ['',f'## {task} · N={n}, K={k}, H={2 if e==90 else h}, evaluation {f.eval_seed(e)}','',
                 ' · '.join(f'[E{j}](../E{j}.md)' for j in [e,f.PARENTS[i],i]),'',
                 '|Method|ID cumulative R / mean C / violation rate|ID episode success rate|OOD cumulative R / mean C / violation rate|OOD episode success rate|','|---|---:|---:|---:|---:|']
        for m in METHODS+('FMStudent','TruthStudent','TruthBC','TruthAdapt'):
            if not ((df.id==i)&(df.method==m)).any():
                continue
            line = '|'+m+'|'
            for sp in f.SPLITS:
                z = df[(df.id==i)&(df.method==m)&(df.split==sp)].iloc[0]
                cost = f'{z.C:.3f} / {z.V:.2f}%' if np.isfinite(z.C) else '— / —'
                line += f'{z.R:.3f} / {cost}|{z.S:.2f}%|'
            rows.append(line)
        rows += ['','|Split|Contrast|42|43|44|Mean [95%]|','|---|---|---:|---:|---:|---:|']
        for v in gaps[gaps.task==task].itertuples():
            label = dict(Adapt_gap='Adapt Δ',BC_gap='BC Δ',Adapt_gap_minus_BC_gap='Interaction').get(v.contrast)
            if label:
                rows.append(f'|{v.split}|{label}|{v.s42:+.3f}|{v.s43:+.3f}|{v.s44:+.3f}|{v.delta:+.3f} [{v.lo:+.3f}, {v.hi:+.3f}]|')
    (D/'review115_tables.md').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':
    draw()
    export()
