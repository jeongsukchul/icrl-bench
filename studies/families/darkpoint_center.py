"""E276. One matched successor from the cached E124 success prefix."""
import json,sys,os,time,fcntl,subprocess,traceback,itertools
from pathlib import Path
import numpy as np
from prefix_spec import ROOT,REPO,raw,modeldir,out,digest,SEEDS,SPLITS,write
from main_review_watch import paused
E=276
P=Path(__file__).parent
D=out(E)
PLAN=REPO/'research/protocols/20261222_darkpoint_center.md'
ES=2026123124
DON=('DPTFull','ASTEROIDFull')
METHODS=('DPT','ASTEROID','Point','FF','FG','GF','GG')
BS=2026141276
def read(p):return json.loads(p.read_text())
def log(x):
    line=time.strftime('%F %T KST')+' | E276 '+x
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def cached(s,sp,d):return out(124)/f'{s}_{sp}_{d}.npz'
def path(s,sp,d,m):return raw(E,s,d+'To'+m,sp)
def meta():
    files=[Path(__file__),PLAN,out(124)/'check.json',out(124)/'registered.md']
    files+=[P/(m+'.py') for m in ('prefix_world','prefix_run','prefix_model','context_probe','reward_fit','control_run','context_collect')]
    files+=[REPO/'src/icrl_bench'/m for m in ('pipelines/crax_posterior.py','envs/crax/dark_env.py','envs/crax/scenarios.py')]
    for s in SEEDS:
        for i,methods in [(80,(*DON,'FitPointFull')),(123,('DarkPointGaussian','DarkPointFM')),(92,('Adapt',))]:
            for m in methods:
                p=modeldir(i,s)/(m+'.msgpack')
                assert digest(p)==read(p.with_suffix('.json'))['sha']
                files.extend([p,p.with_suffix('.json')])
        files.extend(cached(s,sp,d) for sp,d in itertools.product(SPLITS,DON))
    return dict(experiment_id='E276',attempt=1,methods=list(METHODS),donors=list(DON),seeds=list(SEEDS),baseline='FF',
        comparison_suite='darkpoint_center',comparison_variable='goal_center',training_budget='frozen E80 E92 E123, zero updates',
        evaluation_protocol='E124 first success before episode 20, one successor only',eval_seed=ES,bootstrap_seed=BS,
        trials_per_split=256,K=20,H=75,retained_history=True,expected=84,tags=['icrl-comparison','paired-eval','E276'],
        primary='OOD ASTEROIDFull ((FG-FF)+(GG-GF))/2',trigger='84 verified arrays and paired control checks',
        template='ID OOD, paired DPT ASTEROID, conditional curves, W&B',sha256={str(p.relative_to(REPO)):digest(p) for p in files})
def guard(all_files=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    t=read(D/'manifest.json')
    assert digest(D/'registered.md')==digest(PLAN)==t['sha256'][str(PLAN.relative_to(REPO))]
    assert digest(Path(__file__))==t['sha256'][str(Path(__file__).relative_to(REPO))]
    if all_files:assert t==meta()
def history(s,sp,d):
    f=cached(s,sp,d)
    with np.load(f) as z:a=dict(z)
    assert a['seed']==s and a['es']==ES and a['protocol']==digest(out(124)/'registered.md')
    n=len(a['index']);seq=a['seq'];i=np.arange(n);k=a['first_episode'];l=a['lengths'][:,1]
    assert seq.shape==(n,1500,34) and np.all(l>0)
    np.testing.assert_array_equal(np.where(a['reward'].max(1)>0)[0],a['index'])
    np.testing.assert_array_equal(a['length'][a['index']].cumsum(1)[i,k],l)
    np.testing.assert_array_equal((seq[:,:,-1]==1).argmax(1)+1,l)
    assert np.all(seq[i,l-1,-2:]==1)
    keep=k<19
    # Validate only. Never feed the cached successor or teacher context to the policy.
    a['reset']=seq[i[keep],l[keep],:27].copy()
    for h in ('FM','Gaussian'):
        p=raw(124,s,'DarkPointFull'+h,sp)
        assert digest(p)==read(out(124)/'check.json')['sha256'][p.name]
        with np.load(p) as z:
            for name in ('index','goal','worlds','prefix_hash','lengths','length','reward','first_episode'):
                np.testing.assert_array_equal(a[name],z[d+'_'+name])
            a[h]=z[d+'_draws1'][:,0]
    a['keep']=keep
    a['seq']=np.where((np.arange(1500)<l[:,None])[:,:,None],seq,0)
    return a
def hybrids(f,g):
    z={'F':f,'G':g}
    means={k:x[:,:,:2].mean(1,dtype=float) for k,x in z.items()}
    result={}
    for a,b in itertools.product('FG',repeat=2):
        new=z[a][:,0].copy()
        if a!=b:new[:,:2]=new[:,:2].astype(float)-means[a]+means[b]
        result[a+b]=new
    return result
def prepare_estimators():
    import jax,jax.numpy as j
    from prefix_model import Estimator,encode
    from reward_fit import net
    def build(e):
        @jax.jit
        def run(p,x,l,k):
            mask=j.arange(1500)<l[:,None]
            return e.apply(p['est'],encode(p['estmem'],x),mask,k,32,noise=jax.random.normal(k,(32,32,18)))
        return run
    return {m:build(Estimator('Point',18) if m=='Point' else net(80,m)) for m in ('FM','Gaussian','Point')}
def candidates(a,s,sp,d,functions):
    from prefix_world import key
    from prefix_run import load_model
    from reward_fit import model
    n=len(a['seq']);pad=(-n)%32
    x=np.pad(a['seq'],((0,pad),(0,0),(0,0)))
    l=np.pad(a['lengths'][:,1].astype('i'),(0,pad))
    z={};errors=[]
    for m,f in functions.items():
        p=load_model(modeldir(80,s)/'FitPointFull.msgpack') if m=='Point' else model(80,s,m)
        y=np.concatenate([np.asarray(f(p,x[i:i+32],l[i:i+32],key(ES+SPLITS.index(sp),i+DON.index(d)*5000)))
                          for i in range(0,n,32)])[:n]
        if m!='Point':
            err=np.abs(y[:,:,:2]-a[m]).max()
            assert err<=2e-4,(s,d,sp,m,err)
            errors.append(err)
        z[m]=y[a['keep']]
    return z,errors
def simulation(p,direct):
    import jax,jax.numpy as j
    from prefix_model import encode,append,Policy
    from control_run import Controller,features
    @jax.jit
    def roll(par,w,b,keys,ep,x,num,z):
        home,state=p.start(w,b,keys)
        state=state._replace(episode=ep)
        n=len(b)
        mem=encode(par['polmem'],x) if direct else ()
        def one(carry,t):
            st,mem,num,alive=carry
            q=j.concatenate((p.public(st,b),(ep/20)[:,None]),1)
            if direct:
                act=Policy(2,True).apply(par['policy'],mem,j.arange(1500)<num[:,None],q,j.zeros((n,0,18)))
            else:act=Controller(80).apply(par,features(80,q,z))
            nxt,ev=p.step(st,home,w,b,act)
            tok=j.concatenate((q,act,p.sensor(ev),ev.cost[:,None],ev.ended[:,None],ev.reward[:,None]),1)
            if direct:mem,num=append((mem,num),encode(par['polmem'],tok),alive)
            return (nxt,mem,num,alive&~ev.ended),j.where(alive[:,None],tok,0)
        return jax.lax.scan(one,(state,mem,num,j.ones(n,bool)),j.arange(75))[1].swapaxes(0,1)
    return roll
def basics(s,sp,d,a,b):
    ix=a['index'][a['keep']]
    ep=a['first_episode'][a['keep']]+1
    l=a['lengths'][a['keep'],1]
    x=a['seq'][a['keep']]
    assert np.isfinite(x).all() and (ep>=1).all() and (ep<20).all()
    costs=np.zeros((len(ix),20))
    for i,r in enumerate(ix):
        bounds=np.r_[0,np.cumsum(a['length'][r,:ep[i]])]
        assert bounds[-1]==l[i]
        for k,(start,end) in enumerate(zip(bounds,bounds[1:])):
            assert x[i,end-1,-2]==1 and x[i,start:end,-2].sum()==1
            costs[i,k]=x[i,start:end,-3].sum()
    return dict(seed=s,split=sp,donor=d,eval_seed=ES,protocol=digest(PLAN),source=digest(cached(s,sp,d)),
                index=ix,episode=ep,budget=b[ix],world=a['worlds'][ix],num=l,prior_cost=costs,
                prior_reward=(np.arange(20)[None]==ep[:,None]-1).astype(float))
def validate(p,common,code,reset):
    with np.load(p) as f:v=dict(f)
    for k,y in common.items():np.testing.assert_array_equal(v[k],y)
    np.testing.assert_array_equal(v['code'],code)
    x=v['trace'];n=len(code)
    assert x.shape==(n,75,34) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:,0,:27],reset,rtol=0,atol=2e-4)
    assert (np.abs(x[:,:,27:29])<=1.000001).all()
    assert (x[:,:,-2].sum(1)==1).all() and np.isin(x[:,:,-1],[0,1]).all()
    l=x[:,:,-2].argmax(1)+1
    assert (x[np.arange(75)[None,:]>=l[:,None]]==0).all()
    np.testing.assert_array_equal(l,v['length'])
    np.testing.assert_array_equal(x[:,:,-1].sum(1),v['reward'])
    np.testing.assert_array_equal(x[:,:,-3].sum(1),v['cost'])
    assert ((v['cost']>=0)&(v['cost']<=5*l)).all()
    return v
def worker(s):
    guard(True)
    import jax
    from icrl_bench.pipelines.crax_posterior import Protocol
    from prefix_run import load_model
    from control_run import params
    assert jax.default_backend()=='cpu'
    env=Protocol('darkpoint',20,75)
    funcs=prepare_estimators()
    runs=[simulation(env,t) for t in (False,True)]
    actor=params(92,s,'Adapt')
    for sp in SPLITS:
        w,b,keys=map(np.asarray,env.scenarios(ES,11+SPLITS.index(sp),256,sp))
        for d in DON[::-1]:
            guard()
            a=history(s,sp,d)
            np.testing.assert_array_equal(w,a['worlds'])
            info=basics(s,sp,d,a,b)
            z,err=candidates(a,s,sp,d,funcs)
            codes=hybrids(z['FM'],z['Gaussian'])
            codes['Point']=z['Point'][:,0]
            ix=info['index'];n=len(ix)
            for m in METHODS:
                guard()
                dest=path(s,sp,d,m)
                par=load_model(modeldir(80,s)/(m+'Full.msgpack')) if m in METHODS[:2] else actor
                code=codes.get(m,np.zeros((n,0),'f'))
                extra=dict(method=m,draw_error=np.asarray(err))
                if m in ('FF','GG'):extra['pool']=z['FM' if m=='FF' else 'Gaussian']
                if not dest.exists():
                    batch=[]
                    for i in range(0,n,64):
                        guard()
                        j=np.minimum(i+np.arange(64),n-1);ii=ix[j]
                        batch.append(np.asarray(runs[int(m in METHODS[:2])](par,w[ii],b[ii],keys[ii],
                            info['episode'][j].astype('i'),a['seq'][a['keep']][j],info['num'][j].astype('i'),code[j])))
                    t=np.concatenate(batch)[:n]
                    outdata=dict(**info,**extra,code=code,trace=t,length=t[:,:,-2].argmax(1)+1,
                                 reward=t[:,:,-1].sum(1),cost=t[:,:,-3].sum(1))
                    temp=dest.with_suffix('.part.npz')
                    write(temp,**outdata)
                    validate(temp,{**info,**extra},code,a['reset'])
                    temp.replace(dest)
                validate(dest,{**info,**extra},code,a['reset'])
                log(f's{s} {sp} {d} {m} check {n}')

def paired(arr):
    # Same map resampled across seeds, missing rows only if donor never hit before K.
    mask=np.isfinite(arr[:,:,0]);n=mask.sum(1)
    assert n.min()>0
    val=np.nan_to_num(arr)
    seeds=val.sum(1)/n[:,None]
    rng=np.random.default_rng(BS);samples=[]
    for _ in range(20):
        ix=rng.integers(256,size=(500,256))
        samples.extend((val[:,:,0][:,ix].sum(2)/mask[:,ix].sum(2)).mean(0))
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(n=n.tolist(),seeds=seeds.tolist(),mean=seeds.mean(0).tolist(),lo=lo,hi=hi)
def decide(c):
    x=c['OOD']['center']
    if min(x['n'])<20:return 'on hold for insufficient samples'
    if x['hi']<.05:return 'stop claiming a +5%p gain from the Gaussian center'
    if (x['mean'][0]>=.05 and x['lo']>0 and min(v[0] for v in x['seeds'])>0
        and min(c['OOD'][b]['mean'][0] for b in ('F','G'))>0
        and all(a['center']['mean'][1]<=1 and a['center']['mean'][2]<=.01 for a in c.values())):
        return 'follow-up candidate for goal center swap within the safety limit'
    return 'on hold'
def label(m):return m if m in METHODS[:2] else m+' [mixed · includes heuristic]'
def cell(v):return f'{v[0]:.4f} / {v[1]:.4f} / {100*v[2]:.3f}%'
def check_group(s,sp,d):
    a=history(s,sp,d)
    files={m:path(s,sp,d,m) for m in METHODS}
    with np.load(files['FF']) as f:ff=f['pool']
    with np.load(files['GG']) as f:gg=f['pool']
    codes=hybrids(ff,gg)
    n=len(ff)
    for v,h in [(ff,'FM'),(gg,'Gaussian')]:
        assert v.shape==(n,32,18) and np.isfinite(v).all()
        np.testing.assert_allclose(v[:,:,:2],a[h][a['keep']],atol=2e-4,rtol=0)
    for m in ('FG','GF'):
        own,other=(ff,gg) if m=='FG' else (gg,ff)
        np.testing.assert_array_equal(own[:,0,2:],codes[m][:,2:])
        np.testing.assert_allclose(codes[m][:,:2]-other[:,:,:2].mean(1),own[:,0,:2]-own[:,:,:2].mean(1),atol=2e-6,rtol=0)
    with np.load(files['FF']) as f:
        b=np.zeros(256,'f')
        b[f['index']]=f['budget']
    base=basics(s,sp,d,a,b)
    result={}
    for m,p in files.items():
        if m=='Point':
            with np.load(p) as f:codes[m]=f['code']
            assert codes[m].shape==(n,18) and np.isfinite(codes[m]).all()
        z=codes.get(m,np.zeros((n,0),'f'))
        v=validate(p,dict(**base,method=m),z,a['reset'])
        assert max(v['draw_error'])<=2e-4
        result[m]=v
    return result
def curves(v):
    ret,cost=v['prior_reward'].copy(),v['prior_cost'].copy()
    k=v['episode'];ix=np.arange(len(k))
    ret[ix,k]=v['reward'];cost[ix,k]=v['cost']
    mat=np.stack([ret,cost,cost>v['budget'][:,None]],2)
    total=mat.cumsum(1)
    for i in range(20):
        known=(k>=i);branch=k==i
        row=dict(episode=i+1,n=int(known.sum()),branched=int(branch.sum()))
        if known.any():
            r,c,w=mat[known,i].mean(0)
            cr,cc,cw=total[known,i].mean(0)
            row.update(episode_return=r,episode_cost=c,violation=w,cumulative_return=cr,cumulative_cost=cc,mean_cost=cc/(i+1),cumulative_violation=cw/(i+1))
        if branch.any():
            r,c,w=mat[branch,i].mean(0)
            row.update(branch_return=r,branch_cost=c,branch_violation=w)
        yield row
def finish():
    from shape_publish import report,package
    entries=[];paths=[];stats={};lines=[];records={}
    guide='Branch single-episode Return / mean Cost / episode violation rate. The violation rate unit of differences is %p.'
    epi=['# E276 · Up to one episode after the first success','', '[Data and rules](registered.md). Only cases observed up to the given k are aggregated, so the denominator changes. Before the branch it is the collector record. Cells are Return / Cost / episode violation rate, and the cumulative Cost is the episode mean.','',
         '|Collection|Split|Seed|Method|k|Observed count|This episode|Cumulative basis|Cumulative Cost|Branch count|Branch only|','|---|---|---|---|---|---|---|---|---|---|---|']
    seedrows=['# E276 · Paired comparison','',guide,'','|Collection|Split|Seed|Method|Branch count|Outcome|Δ DPT|Δ ASTEROID|','|---|---|---|---|---|---|---|---|']
    for d in DON:
        stats[d]={}
        for sp in SPLITS:
            y={m:np.full((3,256,3),np.nan) for m in METHODS}
            outside={m:[] for m in METHODS[2:]}
            for j,s in enumerate(SEEDS):
                rec=check_group(s,sp,d)
                w=rec['FF']
                if not j:world={}
                for i,b in zip(w['index'],w['world']):np.testing.assert_array_equal(world.setdefault(i,b),b)
                for m,v in rec.items():
                    paths.append(path(s,sp,d,m))
                    y[m][j,v['index']]=np.stack([v['reward'],v['cost'],v['cost']>v['budget']],1)
                    if m in outside:outside[m].append((abs(v['code'][:,:2])>1).any(1).mean())
                    rows=records.setdefault((s,d,m),[dict(episode=i) for i in range(1,21)])
                    for i,row in enumerate(curves(v)):
                        rows[i].update({sp+'/'+key:float(u) for key,u in row.items()})
                        def fmt(prefix):
                            keys={'':('episode_return','episode_cost','violation'),'b':('branch_return','branch_cost','branch_violation'),'c':('cumulative_return','mean_cost','cumulative_violation')}[prefix]
                            return cell([row[k] for k in keys]) if keys[0] in row else '—'
                        epi.append(f"|{d}|{sp}|{s}|{label(m)}|{i+1}|{row['n']}|{fmt('')}|{fmt('c')}|{row.get('cumulative_cost','—')}|{row['branched']}|{fmt('b')}|")
                for m in METHODS:
                    u=np.nanmean(y[m][j],0)
                    seedrows.append(f"|{d}|{sp}|{s}|{label(m)}|{len(w['index'])}|{cell(u)}|{cell(u-np.nanmean(y['DPT'][j],0))}|{cell(u-np.nanmean(y['ASTEROID'][j],0))}|")
            F=y['FG']-y['FF'];G=y['GG']-y['GF']
            contrasts={'center':(F+G)/2,'F':F,'G':G,'interaction':G-F,'background':(y['GF']+y['GG']-y['FF']-y['FG'])/2}
            c=stats[d][sp]={k:paired(v) for k,v in contrasts.items()}
            lines+=['',f'## {d} · {sp}', '',guide+f" Eligible count {c['center']['n']} (seeds 42·43·44).",'',
                    '|Method|Outcome|Δ DPT|Δ ASTEROID|Goal coordinate outside ±1|','|---|---|---|---|---|']
            a={m:np.nanmean(v,axis=1).mean(0) for m,v in y.items()}
            for m,v in a.items():
                rate=f'{np.mean(outside[m]):.3%}' if m in outside else '—'
                lines.append(f"|{label(m)}|{cell(v)}|{cell(v-a['DPT'])}|{cell(v-a['ASTEROID'])}|{rate}|")
            lines+=['','[mixed · includes heuristic] Branch contrast. The 95% interval applies only to the Return difference.','',
                    '|Contrast|Difference|Interval|Return difference by seed|','|---|---|---|---|']
            for k,z in c.items():
                lines.append(f"|{k}|{cell(z['mean'])}|[{z['lo']:+.4f}, {z['hi']:+.4f}]|"+' / '.join(f'{x[0]:+.4f}' for x in z['seeds'])+'|')
    for (s,d,m),rows in records.items():
        cfg,_=package('E276','DarkPoint goal center',d+'ToFF',d+'To'+m,s,rows,K=20,H=75,donor=d,eval_seed=ES,history='full to first success + 1',policy=label(m),trials_per_split=256)
        cfg['job_type']='eval'
        cfg['config'].update(comparison_suite='darkpoint_center',comparison_variable='goal_center',training_budget='frozen E80 E92 E123, zero updates')
        entries.append((cfg,rows))
    assert len(entries)==42 and len(paths)==84
    verdict=decide(stats['ASTEROIDFull'])
    text=['# E276 · DarkPoint swapping only the estimated center on the same history','',f'**{verdict}**','',
      'Branch evaluation of the one episode after the first success. [All episodes](E276/episodes.md) · [By seed](E276/seeds.md) · [Design](E276/registered.md) · [Check](E276/check.json)','',
      'Primary contrast ASTEROIDFull OOD center. F is FG−FF, G is GG−GF, and center is the mean of the two differences. interaction is G−F, background is (GF+GG−FF−FG)/2. Eligible maps were averaged per split and then the three seeds were equally averaged.',
      '',*lines,'',PLAN.read_text().split('## Estimation and execution')[1].split('## Publication')[0]]
    (D/'episodes.md').write_text('\n'.join(epi)+'\n')
    (D/'seeds.md').write_text('\n'.join(seedrows)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',stats=stats,verdict=verdict)
    report('E276',text,verdict,paths,lambda:entries)
    log(verdict)

def pipeline():
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        if not (D/'check.json').exists():
            from concurrent.futures import ThreadPoolExecutor,wait
            def launch(job):
                i,s=job
                cpus=sorted(os.sched_getaffinity(0))[4*i:4*i+4]
                assert cpus
                with (ROOT/f'logs/E276-{s}.log').open('a') as f:
                    return subprocess.call(['taskset','-c',','.join(map(str,cpus)),sys.executable,'-Bu',__file__,str(s)],stdout=f,stderr=subprocess.STDOUT)
            with ThreadPoolExecutor(3) as pool:
                jobs=[pool.submit(launch,j) for j in enumerate(SEEDS)]
                while True:
                    n=sum(path(s,sp,d,m).is_file() for s,sp,d,m in itertools.product(SEEDS,SPLITS,DON,METHODS))
                    state=f'{n}/84 new arrays · {sum(not j.done() for j in jobs)} seed jobs in progress'
                    log(state)
                    (D/'status.md').write_text('# E276\n\n'+time.strftime('%F %T KST')+' · '+state+'\n\n[Design](registered.md)\n')
                    if all(j.done() for j in jobs):break
                    wait(jobs,timeout=30)
            guard(True)
            assert all(j.result()==0 for j in jobs)
            finish()
        guard(True)
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=240,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E276','E276')
        log('Report publication complete')
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        assert not paused(D) and not list((ROOT/'raw').glob('E276-*.npz'))
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import publish,pending
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:worker(int(arg))
