"""Read-only with respect to runs. Descriptive paired audit of E80..112."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
import feedback_spec as f
from prefix_spec import methods as prefix_methods
D=f.ROOT/'reports/cross_task_audit'
D.mkdir(exist_ok=True)
seeds=f.SEEDS
ref=('DPTFull','ASTEROIDFull','PointFull','Gaussian1Full','FM1Full')
metrics=['R','S','C','V','D','post','hitR','missR','first','last','peak10','median']
def stats(r,y,c,v):
    k=r.shape[-1]
    later=y.cumsum(-1)>y
    totals=r.sum(-1).ravel()
    hitR=r[y].mean() if y.any() else np.nan
    missR=r[~y].mean() if (~y).any() else np.nan
    return [totals.mean(),y.mean()*100,c.mean(),v.mean(),y.any(-1).mean()*100,
            100*y[later].mean() if later.any() else np.nan,hitR,missR,
            y[...,:max(1,k//4)].mean()*100,y[...,-max(1,k//4):].mean()*100,
            100*np.sort(totals)[-int(np.ceil(.1*len(totals))):].sum()/totals.sum()
            if totals.min()>=0 and totals.sum()>0 else np.nan,np.median(totals)]
def resample(e,w,sp):
    rng=np.random.default_rng([20261220,e,int(sp=='OOD')])
    _,lab,n=np.unique(w,axis=0,return_inverse=True,return_counts=True)
    assert len(set(n))==1
    b=4000
    weights=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=b)[:,lab]/len(w)
    sw=rng.multinomial(3,[1/3]*3,size=b)/3
    def boot(z):
        return (weights@z.mean(0),np.einsum('bs,bs->b',weights@z.T,sw))
    return boot
def diffrow(key,a,b,boot,arrays):
    x,t=arrays[a],arrays[b]
    z=x[0].sum(-1)-t[0].sum(-1)
    by=z.mean(1)
    loo=(by.sum()-by)/2
    d=np.array([(u-v).mean() for u,v in zip(x[1:],t[1:])])
    u,j=boot(z)
    lo,hi=np.quantile(u,[.025,.975])
    low,high=np.quantile(j,[.025,.975])
    h=4.30265273*by.std(ddof=1)/np.sqrt(3)
    extra=[]
    for u0,v0 in zip(x[1:],t[1:]):
        if np.isnan(u0).all():
            extra.extend([np.nan]*5)
        else:
            gaps=(u0-v0).mean(-1)
            extra.extend([*gaps.mean(1),*np.quantile(boot(gaps)[1],[.025,.975])])
    return [*key,a,b,*by,by.mean(),by.std(ddof=1),int((by>0).sum()),loo.min(),loo.max(),
            lo,hi,low,high,by.mean()-h,by.mean()+h,*d,int((z.mean(0)>0).sum()),int((z.mean(0)<0).sum()),*extra]
def pairs(methods):
    out=set()
    for a in methods:
        for b in ref[:2]:
            if a!=b:out.add((a,b))
    for a,b in combinations(ref[2:],2):out.add((b,a))
    for m in ref+('HTFull','FM8Full','Gaussian8Full'):
        out.add((m,m.replace('Full','Short')))
    for a in ('FM','Gaussian'):
        for b in ('Z','Hold'):out.add((a+'1Full'+b,a+'1Full'))
        out.add((a+'8Full',a+'1Full'))
    for p in ('BC','Adapt','Visit','Est'):
        for a,b in (('FM','Gaussian'),('FM','Point'),('Gaussian','Point')):
            out.add((p+a,p+b))
    for m in ('Point','FM','Gaussian'):
        for a,b in (('Adapt','BC'),('Visit','Adapt'),('Est','Visit'),('Est','Adapt')):
            out.add((a+m,b+m))
        out.add(('TruthAdapt','Adapt'+m))
        out.add(('TruthBC','BC'+m))
        out.add(('Est'+m,'FM1Full'))
    out.update([('FM8Full','Gaussian8Full'),('FMStudent','FM1Full'),('TruthStudent','FMStudent'),
                ('BCFM','FMStudent'),('AdaptFM','FMStudent'),('VisitFM','FMStudent')])
    return sorted((a,b) for a,b in out if a in methods and b in methods)
def audit(i,rows,deltas,curves,energy,files):
    e,p=f.ENV[i],f.PARENTS[i]
    title,n,k,h,*_=f.TASKS[e]
    ready=(f.ROOT/f'reports/E{i}.md').exists()
    checks={}
    for exp in (e,p,i) if ready else (e,p):
        checks.update(json.loads((f.out(exp)/'check.json').read_text())['sha256'])
    paths={m:e for m in prefix_methods(e)}
    paths.update({m:p for m in ['TruthBC','TruthStudent','TruthAdapt','Expert','SawyerFM',*f.REUSE[5:]]
                  if f.raw(p,42,m,'OOD').name in checks})
    if ready:paths.update({m:i for m in f.NEW})
    if i==111:paths['FMStudent']=e
    print(title,len(paths),'verified' if ready else 'before feedback',flush=True)
    for sp in f.SPLITS:
        key=(i,title,sp)
        worlds=None
        arrays={}
        for m,source in paths.items():
            per=[]
            for s in seeds:
                path=f.path(i,s,m,sp) if m in f.METHODS else f.raw(source,s,m,sp)
                assert checks[path.name]==f.digest(path),path
                files.add(path.name)
                with np.load(path) as npz:data=dict(npz)
                assert int(data['seed'])==s and str(data['split'])==sp and int(data['eval_seed'])==f.eval_seed(e)
                ids={a:data[a] for a in ('world','order','starts','keys','budget') if a in data}
                if worlds is None:worlds=ids
                assert worlds.keys()==ids.keys() and all(np.array_equal(worlds[a],v) for a,v in ids.items()),path
                r=data['reward'].astype(float)
                y=data['success'].astype(bool)
                assert r.shape==y.shape==(n,k) and np.isfinite(r).all()
                if i in (102,103,110):np.testing.assert_allclose(r,y*1.)
                if i in (105,106,107):assert np.array_equal(r>0,y)
                c=data.get('cost',np.full_like(r,np.nan)).astype(float)
                v=(c>data['budget'][:,None])*100. if 'budget' in ids else c
                per.append((r,y,c,v))
            arr=tuple(np.stack(v) for v in zip(*per))
            arrays[m]=(arr[0],arr[1]*100.,arr[2],arr[3])
            for s,sub in [('mean',arr)]+list(zip(seeds,per)):
                rows.append([*key,m,source,s,*stats(*sub)])
                r,y,c,v=(a.reshape(-1,k).mean(0) for a in sub)
                for j in range(k):
                    curves.append([*key,m,s,j+1,r[j],y[j]*100,c[j],v[j],r[:j+1].sum(),
                                   100*y[:j+1].mean(),c[:j+1].sum(),c[:j+1].mean(),v[:j+1].mean()])
        boot=resample(e,worlds['world'],sp)
        for a,b in pairs(paths):deltas.append(diffrow(key,a,b,boot,arrays))
    if ready:
        for m in f.NEW:
            for s in seeds:
                z=json.loads(f.trainfile(i,s,m).read_text())
                b=z['base']['energy']
                a=z['probe']['energy']
                energy.append([i,title,m,s,b,a,a/b if b else np.nan,z.get('demo_delta',0),z['steps']])
def main():
    rows,deltas,curves,energy,files=[],[],[],[],set()
    for i in f.ENV:audit(i,rows,deltas,curves,energy,files)
    print('verified',len(files))
    key=['id','task','split']
    for file,data,cols in [
        ('scores',rows,key+['method','src','seed']+metrics),
        ('deltas',deltas,key+['A','B','s42','s43','s44','delta','sd','wins','looMin','looMax','worldLo','worldHi','crossLo','crossHi','seedLo','seedHi','dSuccess','dCost','dViolation','nWin','nLoss']+[m+h for m in ('succ','cost','viol') for h in ('42','43','44','Lo','Hi')]),
        ('episodes',curves,key+['method','seed','episode','r','success','c','violation','cumR','meanS','cumC','meanC','meanV']),
        ('sensitivity',energy,['id','task','method','seed','base','probe','ratio','demo_delta','fresh'])]:
        pd.DataFrame(data,columns=cols).to_csv(D/(file+'.csv'),index=False,float_format='%.9g')
if __name__=='__main__':main()
