"""E280. Frozen, training-prefix-only ranking and paired out-of-corpus errors."""
import fcntl,itertools,json,os,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import fm_factor as f
import center_cross as cc
from prefix_spec import REPO,ROOT,SEEDS,SPLITS,digest,out,raw,write
from main_review_watch import paused
from shape_publish import package,report
P=Path(__file__).parent
D=out(280)
PLAN=REPO/'research/protocols/20261222_loss_rank.md'
VS=2026141280
BS=2026151280
CELLS=f.diag+f.extra+f.new
PANELS=['Train']+[d+'_'+sp for d in cc.DON for sp in SPLITS]
read=f.read
def path(c):return raw(280,c[0],f.method(c),'paired')
def log(msg):
    text=time.strftime('%F %T KST')+' | E280 '+msg
    print(text,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as stream:print(text,file=stream)

def meta():
    files=[PLAN,Path(__file__),P/'fm_factor.py',P/'center_cross.py',P/'shape_publish.py']
    for e in (279,277):
        files.extend([out(e)/'check.json',out(e)/'manifest.json'])
        for name,value in read(out(e)/'check.json')['sha256'].items():
            p=ROOT/'raw'/name
            assert digest(p)==value
            files.append(p)
    for c in CELLS:
        m=f.model(c)
        with np.load(f.file(c)) as z:assert digest(m)==z['model']==read(m.with_suffix('.json'))['sha']
        files.extend([m,m.with_suffix('.json')])
    return dict(experiment_id='E280',attempt=1,comparison_suite='loss_rank',comparison_variable='score_coordinates',
        baseline='A',methods=['A','G'],models=[list(c) for c in CELLS],seeds=list(range(42,48)),collectors=list(SEEDS),
        controls=list(cc.DON),K=20,H=75,retained_history=True,eval_seed=cc.prev.ES,train_eval=f.h.ES,loss_seed=VS,bootstrap_seed=BS,
        evaluation_protocol='first success pre/post, same E277 within-donor maps, E278 train masks',eligible=cc.SIZE,
        training_budget='frozen E279, no labels or updates',tags=['icrl-comparison','diagnostic','E280','loss_rank'],
        expected=36,template='paired goal advantage and risk penalty, 81 one-factor comparisons',trigger='36 matched arrays validated',
        sha256={str(p.relative_to(REPO)):digest(p) for p in files})

def guard(full=False):
    if paused(D) or paused(f.D) or paused(cc.D) or paused(f.h.ARCH.parents[1]):raise SystemExit(8)
    assert os.environ['JAX_PLATFORMS']=='cpu' and not os.environ['CUDA_VISIBLE_DEVICES']
    if full:
        f.guard(True);cc.guard(True)
        assert read(D/'manifest.json')==meta() and digest(PLAN)==digest(D/'registered.md')

def panels():
    from prefix_world import key
    import jax
    x,a=f.inputs()
    ix=a['eligible']
    with np.load(f.h.DATA) as z:truth=z['layout'][a['index'][ix]].reshape(-1,18)/np.float32(1.5)
    np.testing.assert_array_equal(truth[:,:2],a['goal'])
    def noise(seed,k):
        return np.asarray(jax.random.normal(key(seed,int(k)),(32,32,18)))
    eps=np.concatenate([noise(f.h.ES,i) for i in range(0,len(ix),32)])[:len(ix)]
    yield 'Train',ix,x[ix],np.stack((a['first'][ix]-1,a['first'][ix]),1),truth,eps
    for d,sp in itertools.product(cc.DON,SPLITS):
        histories,maps,rows=cc.inputs(d,sp)
        truth=histories[0]['worlds'][maps].reshape(-1,18)/np.float32(1.5)
        seq=np.concatenate([h['seq'][r] for h,r in zip(histories,rows)])
        lengths=np.concatenate([h['lengths'][r,:2] for h,r in zip(histories,rows)])
        seqs=np.concatenate([noise(cc.prev.ES+SPLITS.index(sp),i+cc.DON.index(d)*5000)
                             for i in range(0,int(max(rows[0]))+1,32)])
        yield d+'_'+sp,maps,seq,lengths,np.tile(truth,(3,1)),np.tile(seqs[rows[0]],(3,1,1))

def functions():
    import jax,jax.numpy as j
    from prefix_model import Estimator,encode
    net=Estimator('FM',18)
    def forward(p,x,l,noise):
        mem=encode(p['estmem'],x)
        mask=j.arange(1500)<l[:,None]
        draws=net.apply(p['est'],mem,mask,None,32,noise=noise)
        return draws,mem,mask
    @jax.jit
    def infer(p,x,l,noise):return forward(p,x,l,noise)[0]
    def coordinate_loss(module,mem,mask,y,rng):
        k,r=jax.random.split(rng)
        t=jax.random.uniform(k,(len(y),1,1))
        eps=jax.random.normal(r,(len(y),1,18))
        v=y[:,None]-eps
        h=module.read(j.broadcast_to(module.slots,(len(y),4,32)),mem,mask)
        return j.square(module.flow(h,eps+t*v,t)-v)[:,0]
    @jax.jit
    def train(p,x,l,noise,y,rng):
        z,mem,mask=forward(p,x,l,noise)
        keys=jax.random.split(rng,32)
        loss=jax.vmap(lambda k:net.apply(p['est'],mem,mask,y,k,method=coordinate_loss))(keys)
        ref=net.apply(p['est'],mem,mask,keys[0],target=y,x=x)
        return z,loss.mean(0),abs(loss[0].mean()-ref)
    return infer,train

def build(c,panels,fn):
    from prefix_run import load_model
    from prefix_world import key
    p=load_model(f.model(c),f.PLAN)
    res=dict(cell=c,model=digest(f.model(c)),protocol=digest(PLAN))
    check=0.
    for label,maps,seq,lengths,truth,noise in panels:
        n=len(seq)
        count=1 if label=='Train' else 3
        assert n==len(maps)*count and truth.shape==(n,18) and (lengths[:,1]==lengths[:,0]+1).all()
        out=np.empty((n,2,18),float)
        if label=='Train':loss=np.empty_like(out)
        for i in range(0,n,32):
            guard()
            rows=np.minimum(np.arange(i,i+32),n-1)
            b=min(32,n-i)
            for t in (0,1):
                l=lengths[rows,t].astype('i')
                x=np.where(np.arange(1500)[None,:,None]<l[:,None,None],seq[rows],0.)
                assert np.all(x[:,:,-1].sum(1)==t) and np.all((l>=0)&(l<=1500))
                if label=='Train':
                    z,losses,err=fn[1](p,x,l,noise[rows],truth[rows],key(VS,i))
                    assert float(err)<1.e-5
                    check=max(check,float(err))
                    loss[i:i+b,t]=np.asarray(losses)[:b]
                else:z=fn[0](p,x,l,noise[rows])
                out[i:i+b,t]=np.asarray(z)[:b].mean(1,dtype=float)
        if label=='Train':res.update(velocity=loss,loss_error=check)
        res[label+'_maps']=maps
        res[label+'_truth']=truth[:len(maps)]
        res[label+'_center']=out.reshape(count,len(maps),2,18)
    return res

def validate(c,source,panels):
    metrics={}
    with np.load(source) as a:
        np.testing.assert_array_equal(a['cell'],c)
        assert a['model']==digest(f.model(c)) and a['protocol']==digest(PLAN)
        loss=a['velocity']
        assert loss.shape==(580,2,18) and np.isfinite(loss).all() and loss.min()>=0 and 0<=a['loss_error']<1e-5
        for label,maps,_,_,truth,_ in panels:
            z=a[label+'_center']
            np.testing.assert_array_equal(a[label+'_maps'],maps)
            np.testing.assert_array_equal(a[label+'_truth'],truth[:len(maps)])
            assert z.shape==((1 if label=='Train' else 3),len(maps),2,18) and np.isfinite(z).all()
            if label=='Train':
                with np.load(f.file(c)) as prev:
                    np.testing.assert_allclose(z[0,:,:,:2],prev['draws'].mean(2,dtype=float),rtol=0,atol=.0002)
            elif c in f.diag:
                d,sp=label.split('_')
                with np.load(raw(277,c[0],d,sp)) as prev:
                    np.testing.assert_array_equal(maps,prev['maps'])
                    ref=prev['draws'][:,:,1].mean(-2,dtype=float).transpose(0,2,1,3)
                    np.testing.assert_allclose(z[...,:2],ref,rtol=0,atol=.0002)
            e=np.square(z-truth[:len(maps),None,:]).mean(0)
            metrics[label]=np.stack([e[:,:,:2].mean(2),e[:,:,2:].mean(2)],2)
    return loss.mean(0),metrics

def contrast(cells,results):
    scores=np.stack([results[c][0][1] for c in cells])
    A=scores.mean(1);G=scores[:,:2].mean(1)
    pairs=[(i,j) for i,j in itertools.combinations(range(len(cells)),2) if sum(a!=b for a,b in zip(cells[i],cells[j]))==1]
    assert len(pairs)==(81 if len(cells)==27 else 12)
    i,j=np.array(pairs).T
    axes=np.argmax(np.array(cells)[i]!=np.array(cells)[j],1)
    w=(np.sign(A[j]-A[i])-np.sign(G[j]-G[i]))/2
    stats=dict(disagree=int(np.count_nonzero(w)),n=len(w),panels={})
    for label in PANELS:
        e=np.stack([results[c][1][label] for c in cells])
        delta=(e[i]-e[j])*w[:,None,None,None]*np.array([1,-1])
        m=delta.mean(0)
        rng=np.random.default_rng(BS)
        boot=m[:,1][rng.integers(len(m),size=(10000,len(m)))].mean(1)
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        stats['panels'][label]=dict(before=m[:,0].mean(0).tolist(),after=m[:,1].mean(0).tolist(),
            change=(m[:,1]-m[:,0]).mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),
            axes=[delta[axes==a,:,1,:].mean((0,1)).tolist() for a in range(3)])
    return stats

def decide(main):
    p=main['panels']
    m=p['ASTEROIDFull_OOD']
    if (m['after'][0]>=.005 and m['lo'][0]>0 and m['hi'][1]<=.005
        and min(p[k]['after'][0] for k in ('ASTEROIDFull_ID','DPTFull_OOD'))>0):
        return 'goal-loss contrast first'
    if m['hi'][0]<.005:return 'goal-only ranking expansion stopped'
    if m['lo'][1]>.005:return 'on hold due to increased hazard loss'
    return 'ranking improvement on hold'

def finish(results):
    stats={k:contrast(cs,results) for k,cs in [('main',f.new),('dev',f.dev)]}
    verdict=decide(stats['main'])
    lines=['# E280 · FM loss and position error on DarkPoint first-success histories','',
        '[Before/after metrics of the 36 models](E280/cells.md) · [Verification](E280/check.json) · [Pre-registration](E280/registered.md)','',
        'Offline diagnostic. [heuristic] In pairs differing in only one training-randomness axis, the model with the lower 18-coordinate velocity loss (A) or goal two-coordinate loss (G) right after the training history is picked. Ties are averaged uniformly, and pairs with the same selection have difference 0. Not applied to a policy.',
        '', '[ground-truth reference] The actual map xy/1.5 was used for the velocity loss and the sample-center MSE. Additional rules of the original collection [unverified]. R is the just-after goal MSE A−G, and H diff is the hazard-coordinate MSE G−A. Positive R is a reduction of goal error by G, and positive H diff is an increase of hazard error. Hazard error is not actual Cost.',
        '', '580 of the 648 E30 training maps. DPTFull·ASTEROIDFull are the history sources of E124. Evaluation seed 2026123124, the successful maps common to collection seeds 42·43·44 per source among 256 each for ID and OOD. K20 H75 history kept. Training sample key 2026141278, recomputed velocity key 2026141280. No training or rollouts.',
        '', 'The primary analysis is ASTEROIDFull OOD for the 45·46·47 combination. 42·44 are for development and 43 for the control check. Conditional 95% intervals keeping the three collection seeds and all pairs together within each map.',
        '', '|Combination|History|Maps|Selection disagreement|R [95%]|H diff [95%]|','|---|---|---|---|---|---|']
    table=['# E280 · Estimation error before and after the first success','','[ground-truth reference] Center error of 32 samples relative to the actual map. I initialization, Q query sampling, N flow time·noise. The A·G·hazard velocity losses were recomputed after freezing on the E30 training prefixes. Additional rules of the original collection [unverified].','','|I/Q/N|History|Goal just before|Just after|Change|Hazard just before|Just after|Change|','|---|---|---|---|---|---|---|---|']
    for k,s in stats.items():
        for label,m in s['panels'].items():
            if label=='Train':continue
            size=len(results[CELLS[0]][1][label])
            intervals=[f"{m['after'][j]:+.6f} [{m['lo'][j]:+.6f}, {m['hi'][j]:+.6f}]" for j in (0,1)]
            lines.append(f"|{k}|{label}|{size}|{s['disagree']}/{s['n']}|"+'|'.join(intervals)+'|')
    lines+=['','These are map-reuse, success-conditional results. The causal effect of loss weights, rollout performance and the population effect over new training seeds are not judged. [Detailed contrasts](E280/statistics.json)']
    entries=[]
    for c,(v,e) in results.items():
        rows=[{'phase':t,'Train/velocity_all':float(v[t].mean()),'Train/velocity_goal':float(v[t,:2].mean()),'Train/velocity_risk':float(v[t,2:].mean())} for t in (0,1)]
        for label,err in e.items():
            b,a=err.mean(0)
            table.append('|'+ '/'.join(map(str,c))+'|'+label+'|'+ '|'.join(f'{z:.7f}' for z in [b[0],a[0],a[0]-b[0],b[1],a[1],a[1]-b[1]])+'|')
            for t in (0,1):
                for j,name in enumerate(('goal','risk')):
                    rows[t][label+'/'+name+'_mse']=float(err[:,t,j].mean())
        cfg,_=package('E280','FM loss rank','A',f.method(c),c[0],rows,K=20,H=75,eval_seed=cc.prev.ES,
            query_seed=c[1],noise_seed=c[2],loss_seed=VS,retained_history=True,collector_seeds=list(SEEDS))
        cfg['config'].update(comparison_suite='loss_rank',comparison_variable='score_coordinates')
        entries.append((cfg,rows))
    table+=['','|I/Q/N|Before A|Before G|Before hazard|After A|After G|After hazard|','|---|---|---|---|---|---|---|']
    for c,(v,_) in results.items():
        table.append('|'+ '/'.join(map(str,c))+'|'+'|'.join(f'{m:.7f}' for t in v for m in (t.mean(),t[:2].mean(),t[2:].mean()))+'|')
    (D/'cells.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=verdict,**stats)
    report('E280',lines,verdict,list(map(path,CELLS)),lambda:entries)
    log(verdict)

def pipeline():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        data=list(panels())
        assert [p[0] for p in data]==PANELS
        fn=functions()
        results={}
        for c in CELLS:
            guard()
            dest=path(c)
            if not dest.exists():
                tmp=D/(dest.name+'.part.npz')
                write(tmp,**build(c,data,fn))
                validate(c,tmp,data)
                tmp.replace(dest)
            results[c]=validate(c,dest,data)
            print(time.strftime('%T'),c,len(results),flush=True)
        guard(True)
        assert set((ROOT/'raw').glob('E280-*.npz'))==set(map(path,CELLS))
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={path(c).name:digest(path(c)) for c in CELLS}
        else:finish(results)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],check=True,timeout=180)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E280','E280')
        log('publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        guard(True) if D.exists() else guard()
        f.guard(True);cc.guard(True)
        assert not list((ROOT/'raw').glob('E280-*.npz'))
        record=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**record)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:raise ValueError(arg)
