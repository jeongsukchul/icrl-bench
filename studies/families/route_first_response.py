"""E273. Exact first-episode branching using common random numbers on fresh HiddenRoute maps."""
import fcntl, hashlib, itertools, json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
from prefix_spec import ROOT,REPO,SEEDS,SPLITS,modeldir,out,raw,write,digest,SPEC
from control_spec import SPEC as CONTROL
from main_review_watch import paused
E=273
D=out(E)
P=Path(__file__).resolve().parent
PLAN=REPO/'research/protocols/20261222_route_first_response.md'
N,K,H,ES,BS=512,20,75,2026140273,2026141273
FAMILIES=('FM','Gaussian')
METHODS=('DPT','ASTEROID','Point')+tuple(a+b for a in FAMILIES for b in ('Fresh','Hold','Pass','Reward'))
def log(msg):
    line=time.strftime('%F %T KST')+' | E273 '+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f: print(line,file=f)
    print(line,flush=True)
def read(p):return json.loads(p.read_text())
def meta():
    paths=[Path(__file__),D/'registered.md',SPEC,CONTROL]+[P/(f+'.py') for f in ('control_run','prefix_world','prefix_run','prefix_model','prefix_spec','control_spec','common')]
    assert PLAN.read_bytes()==paths[1].read_bytes()
    for s in SEEDS:
        for m in ['DPTFull','ASTEROIDFull','FitPointFull','FitFMFull','FitGaussianFull','Adapt']:
            a=m=='Adapt'
            f=modeldir(93 if a else 81,s)/(m+'.msgpack')
            paths.extend([f,f.with_suffix('.json')])
            c=read(paths[-1])
            assert c['sha']==digest(f) and c['protocol']==digest(CONTROL if a else SPEC)
    return dict(experiment_id='E273',methods=list(METHODS),baseline='FMFresh',seeds=list(SEEDS),attempt=1,
        comparison_suite='route273',comparison_variable='first_public_progress',training_budget='frozen E81/E93, 0 updates',
        eval_seed=[ES,ES+1],bootstrap_seed=BS,K=K,H=H,retained_history=True,trials_per_split=N,
        evaluation_protocol='fresh ID and OOD maps, paired public prefix, budget 0 per episode',
        tags=['icrl-comparison','E273','paired-eval','frozen'],primary='OOD FMPass vs FMFresh FMHold FMReward',
        expected=66,template='paired controls, ID OOD, seeds and episodes, W&B',
        trigger='all 66 verified arrays and matching first episodes',sha256={str(f.relative_to(REPO)):digest(f) for f in paths})
def guard():
    if paused(D) or any((ROOT.parent/'transfer_interventions_1217'/k).exists() for k in ['PAUSE','STOP']):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    assert meta()==read(D/'manifest.json')
def bank(sp,n=N):
    es=ES+SPLITS.index(sp)
    rng=np.random.default_rng(es)
    goals=np.stack((rng.integers(0,3,n),rng.uniform(-.75,.75,n),rng.uniform(*((.68,.86) if sp=='OOD' else (.9,1.1)),size=n)),1).astype('f')
    return dict(world=goals,starts=np.random.default_rng(es+23).uniform(-1,1,(n,K,2)))
def combine(f,h,rule):
    assert f.keys()==h.keys()
    for k in f:np.testing.assert_array_equal(f[k][:,0],h[k][:,0])
    mask=f['passed' if rule=='Pass' else 'success'][:,0]
    return {k:np.where(mask.reshape((-1,)+(1,)*(v.ndim-1)),h[k],v) for k,v in f.items()}
def runner(kind,n):
    from control_run import Controller,features,Deploy,Game,Agent,append,encode,params,load_model
    import jax
    import jax.numpy as j
    assert jax.default_backend()=='cpu'
    g=Game.__new__(Game)
    g.e,g.n,g.k,g.h,g.paper,g.a,g.d,g.sets=81,n,K,H,False,2,4,{sp:bank(sp,n) for sp in SPLITS}
    direct=kind in ('DPT','ASTEROID')
    class Trial(Deploy):
        attempt_trace=True
        def init(self,n):
            mem,num,last,_=super().init(n)
            return mem,num,last,j.zeros((n,8))
        def act(self,p,st,q,rng,ep,mode):
            mem,num,last,saved=st
            def proposal(_):
                k=jax.random.split(rng)[0]
                fresh=jax.random.normal(k,(len(q),1,4))
                noise=j.where((mode==1)&(ep>0),saved[:,None,4:],fresh)
                mask=j.arange(self.length)[None]<num[:,None]
                z=self.base.est.apply(p['est'],mem,mask,k,1,noise=noise)[:,0]
                return j.concatenate((jax.nn.one_hot(j.argmax(z[:,:3],1),3),z[:,3:],noise[:,0]),1)
            z=jax.lax.cond(last==ep,lambda _:saved,proposal,None)
            return Controller(81).apply(p['actor'],features(81,q,z[:,:4])),z
    ag=Agent(kind,4,2,True,K*H) if direct else Trial(g,kind)
    collect=g.make_roll(ag,False)
    def run(s,sp,hold):
        p=load_model(modeldir(81,s)/((kind if direct else 'Fit'+kind)+'Full.msgpack'))
        if not direct:p['actor']=params(93,s,'Adapt')
        r,c,y,l,*other=collect(p,sp,np.arange(n),K,int(hold),ES+SPLITS.index(sp))
        data=dict(reward=r,cost=c,success=y,length=l,budget=np.zeros_like(c))
        if not direct:
            z,t=other
            assert t.shape==(n,K,H,14)
            passed=((t[:,:,:,0]<.5)&(t[:,:,:,9]>=.5)&(t[:,:,:,11]==0)).any(2)
            np.testing.assert_array_equal(t[:,:,:,11].sum(2),c)
            np.testing.assert_array_equal(t[:,:,:,13].sum(2),r)
            assert not (y&~passed).any()
            token=np.stack([np.frombuffer(hashlib.sha256(x.tobytes()).digest(),dtype='u1') for x in t[:,0]])
            data.update(passed=passed,code=z[:,:,:4],noise=z[:,:,4:],prefix=token[:,None,:],first=t[:,:1])
        return data
    return run
def validate(x,m,n=N):
    assert all(v.shape[0]==n and np.isfinite(v).all() for v in x.values())
    for k in ('reward','cost','success','length','budget'):assert x[k].shape==(n,K)
    assert np.array_equal(x['reward'],x['success']) and (x['budget']==0).all()
    assert np.isin(x['cost'],[0,1]).all() and np.isin(x['reward'],[0,1]).all()
    assert (x['reward']+x['cost']<=1).all() and ((x['length']>=1)&(x['length']<=H)).all()
    if 'noise' in x:
        same=(x['noise'][:,1:]==x['noise'][:,:1]).all(2)
        hold=np.full(n,m.endswith('Hold'))
        if m.endswith('Reward'):hold=x['success'][:,0]
        if m.endswith('Pass'):hold=x['passed'][:,0]
        assert (same==hold[:,None]).all()
        assert np.all(x['code'][:,:,:3].sum(2)==1)
        t=x['first'][:,0]
        assert np.array_equal(x['passed'][:,0],((t[:,:,0]<.5)&(t[:,:,9]>=.5)&(t[:,:,11]==0)).any(1))
        for tok,h in zip(t,x['prefix'][:,0]):assert hashlib.sha256(tok.tobytes()).digest()==h.tobytes()
def load(s,m,sp):
    with np.load(raw(E,s,m,sp)) as a:x=dict(a)
    for k,v in dict(**bank(sp),method=m,seed=s,split=sp,eval_seed=ES+SPLITS.index(sp),protocol=digest(PLAN)).items():
        np.testing.assert_array_equal(x.pop(k),v)
    validate(x,m)
    return x
def worker(s):
    assert s in SEEDS
    for kind in ('FM','Gaussian','Point','DPT','ASTEROID'):
        run=None
        for sp in SPLITS:
            trials={}
            for suffix in (('Fresh','Hold','Pass','Reward') if kind in FAMILIES else ('',)):
                guard()
                m=kind+suffix
                f=raw(E,s,m,sp)
                if not f.exists():
                    if suffix in ('Pass','Reward'):x=combine(trials['Fresh'],trials['Hold'],suffix)
                    else:
                        if run is None:run=runner(kind,N)
                        x=run(s,sp,suffix=='Hold')
                    validate(x,m)
                    write(f,**x,**bank(sp),method=m,seed=s,split=sp,eval_seed=ES+SPLITS.index(sp),protocol=digest(PLAN))
                trials[suffix]=load(s,m,sp)
                log(f's{s} {sp} {m} saved-file verification complete')

def label(m):return m if m in ('ASTEROID','DPT') else m+' [mixed · includes heuristic]'
def cell(v):return f'{v[0]:.4f} / {v[1]:.4f} / {100*v[2]:.3f}%'
def verdict(ds):
    if all(x[0]>=.6 and x[1]>0 and min(x[3])>0 and x[4]<=.01 for x in ds):return 'candidate for using public partial progress'
    if any(x[2]<.6 for x in ds):return 'claim of a +0.6 joint gain over the three contrasts stopped'
    return 'on hold'
def finish():
    from shape_publish import report,package
    paths=[];entries=[];results={};partial={}
    curves=['# E273 · all episodes and seeds','', 'The first three values are Return / Cost / violation rate of the episode, and the next three are cumulative Return / mean Cost / episode violation rate. [Design and rules](registered.md)','',
            '|Split|Method|Seed|Episode|This episode|Cumulative basis|Cumulative Cost|','|---|---|---|---:|---|---|---:|']
    for s in SEEDS:
        for sp in SPLITS:
            records={m:load(s,m,sp) for m in METHODS}
            for kind in FAMILIES:
                a,b=[records[kind+x] for x in ['Fresh','Hold']]
                for rule in ('Reward','Pass'):
                    for k,v in combine(a,b,rule).items():np.testing.assert_array_equal(records[kind+rule][k],v)
                partial[s,sp,kind]=a['passed'][:,0]&~a['success'][:,0]
            np.testing.assert_array_equal(records['FMFresh']['noise'],records['GaussianFresh']['noise'])
            for m,x in records.items():
                paths.append(raw(E,s,m,sp))
                results[s,sp,m]=np.stack([x['reward'],x['cost'],x['cost']>x['budget']],axis=-1).astype(float)
        for m in METHODS:
            metrics=[dict(episode=i) for i in range(1,K+1)]
            for sp in SPLITS:
                avg=results[s,sp,m].mean(0)
                for i,(step,cs) in enumerate(zip(avg,avg.cumsum(0)),1):
                    prefix=cs/[1,i,i]
                    curves.append(f'|{sp}|{label(m)}|{s}|{i}|{cell(step)}|{cell(prefix)}|{cs[1]:.4f}|')
                    vals=dict(episode=i,episode_return=step[0],episode_cost=step[1],violation=step[2],cumulative_return=cs[0],
                              cumulative_cost=cs[1],mean_cost=prefix[1],cumulative_violation=prefix[2])
                    metrics[i-1].update({sp+'/'+k:float(v) for k,v in vals.items()})
            cfg,_=package('E273','HiddenRoute first progress','FMFresh',m,s,metrics,environment='HiddenRoute',K=K,H=H,
                          history='full public across episodes',eval_seed=[ES,ES+1],trials_per_split=N)
            cfg['job_type']='eval'
            cfg['config'].update(comparison_suite='route273',comparison_variable='first_public_progress',training_budget='frozen E81/E93, 0 updates',
                              source='paired prefix branch' if m.endswith(('Reward','Pass')) else 'rollout',policy=label(m))
            entries.append((cfg,metrics))
    assert len(paths)==66 and len(entries)==33
    vals={(sp,m):np.stack([results[s,sp,m].sum(1)/[1,K,K] for s in SEEDS]) for sp in SPLITS for m in METHODS}
    paired=['# E273 · per-seed paired differences','', 'Differences in cumulative Return / mean Cost / episode violation rate (%p). [Design and rules](registered.md)','',
            '|Split|Method|Contrast|42|43|44|','|---|---|---|---|---|---|']
    lines=['[All episodes and training seeds](E273/episodes.md) · [paired differences](E273/paired.md) · [verification](E273/check.json)','',
           'Information·rules and limitations of the pre-registered design','',PLAN.read_text().split('## Information and execution rules')[1].split('## Verification and report')[0].replace('](20261220_','](../../../../research/protocols/20261220_'),
           '## Primary contrast and isomorphic contrasts','',
           '|Method|Contrast|OOD cumulative Return difference [95% interval]|42·43·44|ID ΔCost / Δ violation %p|OOD ΔCost / Δ violation %p|','|---|---|---|---|---|---|']
    stats=[]
    ix=np.random.default_rng(BS).integers(0,N,(10000,N))
    for kind in FAMILIES:
        for suffix in ('Fresh','Hold','Reward'):
            m,b=kind+'Pass',kind+suffix
            delta=[vals[sp,m]-vals[sp,b] for sp in SPLITS]
            v=delta[1][:,:,0]
            lo,hi=np.quantile(v.mean(0)[ix].mean(1),[.025,.975])
            by=v.mean(1)
            safety=np.stack([a.mean((0,1))[1:] for a in delta])
            if kind=='FM':stats.append((v.mean(),lo,hi,by,safety.max()))
            lines.append(f'|{label(m)}|{label(b)}|{v.mean():+.4f} [{lo:+.4f},{hi:+.4f}]|'+
                         ' / '.join(f'{u:+.4f}' for u in by)+'|'+''.join(f'{c:+.4f} / {100*w:+.3f}|' for c,w in safety))
    decision=verdict(stats)
    if any(v[-1]>.01 for v in stats):decision+=' · recommendation on hold because the safety limit is exceeded'
    for sp in SPLITS:
        lines+=['','## '+sp,'','Cumulative Return / mean Cost / episode violation rate. The last value of a difference is in %p.','',
                '|Method|Performance|Δ DPT|Δ ASTEROID|','|---|---|---|---|']
        for m in METHODS:
            a=vals[sp,m]
            lines.append('|'+label(m)+'|'+cell(a.mean((0,1)))+'|'+''.join(cell((a-vals[sp,b]).mean((0,1)))+'|' for b in METHODS[:2]))
            for b in METHODS[:2]+('FMFresh','FMHold','FMReward','GaussianFresh','GaussianHold','GaussianReward'):
                diff=(a-vals[sp,b]).mean(1)
                paired.append(f'|{sp}|{label(m)}|{label(b)}|'+'|'.join(map(cell,diff))+'|')
        for kind in FAMILIES:
            mask=np.stack([partial[s,sp,kind] for s in SEEDS])
            diff=vals[sp,kind+'Pass']-vals[sp,kind+'Reward']
            assert not diff[~mask].any()
            sub=cell(diff[mask].mean(0)) if mask.any() else 'not applicable'
            lines+=['',f'{label(kind)}: over the {mask.sum()}/{mask.size} cases not successful after a first-episode pass, the Pass−Reward paired difference is {sub}.']
    lines+=['','In W&B eval: cumulative_return, mean_cost, cumulative_violation per ID/episode, OOD/episode. Training-seed uncertainty is not included in the intervals.']
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'paired.md').write_text('\n'.join(paired)+'\n')
    write_entries=json.dumps(entries,allow_nan=False,ensure_ascii=False)
    (D/'entries.json').write_text(write_entries)
    report('E273',lines,decision,paths,lambda:entries)
    log(decision)

def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        if not (D/'check.json').exists():
            from concurrent.futures import ThreadPoolExecutor,wait
            def launch(job):
                i,s=job
                cpus=sorted(os.sched_getaffinity(0))[4*i:4*i+4]
                assert cpus
                with (ROOT/f'logs/E273-{s}.log').open('a') as f:
                    return subprocess.call(['taskset','-c',','.join(map(str,cpus)),sys.executable,'-Bu',__file__,str(s)],stdout=f,stderr=subprocess.STDOUT)
            with ThreadPoolExecutor(3) as pool:
                jobs=[pool.submit(launch,j) for j in enumerate(SEEDS)]
                while True:
                    n=len(list((ROOT/'raw').glob('E273-*.npz')))
                    state=f'{n}/66 · {sum(not j.done() for j in jobs)} seed jobs in progress'
                    log(state)
                    (D/'status.md').write_text('# E273\n\n'+time.strftime('%F %T KST')+' · '+state+'\n\n[Design](registered.md)\n')
                    if all(j.done() for j in jobs):break
                    wait(jobs,timeout=30)
            guard()
            assert all(j.result()==0 for j in jobs)
            finish()
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=150,check=True)
        except Exception:traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E273','E273')
        log('report publishing complete')
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E273-*.npz'))
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:worker(int(arg))
