"""Density-shape screen in metres, on held-out archive histories only."""
from common import *
import csv,sys
from scipy.ndimage import gaussian_filter,maximum_filter,map_coordinates
from scipy.spatial.distance import pdist
D=ROOT/'reports/E29'
NAMES=['G','FM16','FM64','Moment']
STEP=.04
def score(x,y,bw):
    # KDE by Gaussian smoothing a fine regular grid. Edges include 4 bandwidths beyond observations.
    bound=np.ceil((max(1.5,np.abs(x).max())+.65)/STEP)*STEP
    assert bound<15 and np.isfinite(x).all()
    n=int(round(2*bound/STEP))
    grid=np.histogram2d(*x.T,bins=n,range=[[-bound,bound]]*2)[0]
    z=gaussian_filter(grid,bw/STEP,mode='constant')
    cy=map_coordinates(z,((y+bound)/STEP-.5)[:,None],order=1)[0]
    inside90=(z[z>cy].sum()/z.sum()<=.9)
    peaks=np.argwhere((z==maximum_filter(z,3)) & (z>=.30*z.max()))
    for i,a in enumerate(peaks):
        for b in peaks[i+1:]:
            if np.linalg.norm(b-a)*STEP<.45: continue
            t=np.linspace(a,b,51)
            valley=map_coordinates(z,t.T,order=1).min()
            if valley <= .8*min(z[tuple(a)],z[tuple(b)]):return True,inside90
    return False,inside90

def eval_seed(s):
    f=np.load(D/f'draws-fm-{s}.npz'); g=np.load(D/f'draws-gaussian-{s}.npz')
    for name in ('positions','hit','ids','goal','noise'):np.testing.assert_array_equal(f[name],g[name])
    loc=f['points'][0].astype(float)
    mean=loc.mean(-2,keepdims=True)
    cov=np.einsum('...ki,...kj->...ij',loc-mean,loc-mean)/(loc.shape[-2]-1)
    residual=np.random.default_rng([2026122429,79,s]).standard_normal(loc.shape)
    mom=mean+np.einsum('...ij,...kj->...ki',np.linalg.cholesky(cov+1e-8*np.eye(2)),residual)
    allx=[g['points'][0],loc,f['points'][1],mom]
    hit=f['hit']; target=f['goal']
    rows=[]
    for method,xx in zip(NAMES,allx):
        for i,k in np.ndindex(hit.shape):
            x=xx[i,k].astype(float);y=target[i]
            m1,hdr=score(x,y,.10)
            m2,_=score(x,y,.15)
            dev=np.linalg.norm(x-y,axis=1)
            invalid=(np.abs(x).max(1)>1.195)|(np.linalg.norm(x,axis=1)<.405)
            rows.append(dict(seed=s,method=method,id=int(f['ids'][i]),prefix_pct=k*25,step=int(f['positions'][i,k]),
                found=int(hit[i,k]),sep10=int(m1),sep15=int(m2),stable=int(m1 and m2),
                hdr90=int(hdr),mean_error=float(np.linalg.norm(x.mean(0)-y)),draw_error=dev.mean(),
                energy=dev.mean()-.5*pdist(x).mean(),in_radius=(dev<=.3).mean(),
                outside=invalid.mean(),clip=(np.abs(x).max(1)>1.5).mean()))
    with (D/f'xy-modes-{s}.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for label,cond in [('initial',lambda r:r['step']==0),('miss',lambda r:r['step']>0 and not r['found']),('found',lambda r:r['found'])]:
        for name in NAMES:
            a=[r for r in rows if r['method']==name and cond(r)]
            print(s,label,name,len(a),{k:round(np.mean([r[k] for r in a]),4) for k in ['stable','energy','in_radius','mean_error','outside']},flush=True)
    if s==42:chart(f,g)
    write(D/f'xy-done-{s}.json',rows=len(rows))

def chart(f,g):
    os.environ['MPLCONFIGDIR']=str(ROOT/'tmp/mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.lines import Line2D
    data=REPO/'runs/queue_speed_1215/v100/prep/archive/data.npz'
    with np.load(data) as a:frames=a['frames'][f['ids'][:3]]
    for i in range(3):
        fig,axes=plt.subplots(2,5,figsize=(13,6.1),facecolor='white')
        goal=f['goal'][i]
        for col,k in enumerate(f['positions'][i]):
            for row,model in enumerate((g,f)):
                ax=axes[row,col]
                x=model['points'][0,i,col]
                ax.set(xlim=(-1.5,1.5),ylim=(-1.5,1.5),aspect='equal',xticks=[-1,0,1],yticks=[-1,0,1])
                ax.tick_params(length=0,labelcolor='#687689',labelsize=8)
                for spine in ax.spines.values():spine.set_color('#d5dce5')
                ax.set_facecolor('#f7f9fc')
                ax.axhline(0,lw=.6,color='#dae3ec');ax.axvline(0,lw=.6,color='#dae3ec')
                prefix=frames[i,:k+1]
                pos=prefix[:,12:14]*1.5
                # No line across soft resets.
                pos=pos.copy();pos[prefix[:,29]>0]=np.nan
                ax.plot(*pos.T,color='#718096',alpha=.52,lw=.65)
                color=['#2d63ae','#018b79'][row]
                ax.scatter(*x.T,s=6,alpha=.30,c=color,linewidths=0)
                ax.add_patch(Circle(goal,.30,ec='#b93f25',fill=False,lw=1.35))
                ax.scatter(*goal,c='#b93f25',marker='*',s=82,edgecolors='white',linewidth=.6,zorder=5)
                if col==0:ax.set_ylabel(['Gaussian','Flow matching'][row],weight='bold',size=11,color=color)
                if row==0:ax.set_title(f'{col*25}%   /   t={k}',size=10.5,color='#192c44',weight='bold',pad=9)
                if row==1:ax.set_xlabel('Found' if f['hit'][i,col] else 'Not found',fontsize=9,color='#263851')
        fig.subplots_adjust(top=.79,bottom=.12,left=.055,right=.98,hspace=.17,wspace=.16)
        fig.text(.05,.925,f'DarkPoint   /   Goal estimates across one held-out history',fontsize=17,color='#152b47',weight='bold')
        fig.text(.05,.86,f'Test layout {int(f["ids"][i])}   •   seed 42   •   512 draws per panel   •   XY in metres   •   last valid step = 100%',size=10.5,color='#456484')
        fig.text(.05,.027,'Red star and circle show the hidden target and success radius for evaluation.   Grey path shows the available history.   Axes show the arena only.',size=9.5,color='#456484')
        fig.savefig(D/f'goal-map-{i+1}.png',dpi=140);plt.close(fig)
if __name__=='__main__':
    seed=int(sys.argv[1])
    start=time.monotonic()
    while not (D/f'draws-gaussian-{seed}.npz').exists():
        if (ROOT/'STOP').exists() or time.monotonic()-start>14400:raise SystemExit(8)
        time.sleep(10)
    eval_seed(seed)
