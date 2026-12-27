"""E281. Locked E280 choices on a disjoint split with verified roll-in actions."""
import fcntl,itertools,json,os,sys,subprocess,time,traceback
from pathlib import Path
import numpy as np
import loss_rank as old
from prefix_spec import REPO,ROOT,digest,out,raw,write
from main_review_watch import paused
from shape_publish import package,report
f=old.f
h=f.h
read=f.read
D=out(281)
PLAN=REPO/'research/protocols/20261222_archive_transfer.md'
TEACHER=h.DATA.parent.parent/'teacher'
P=Path(__file__).parent
ES=2026141281
BS=2026151281
CELLS=f.new
def path(c):return raw(281,c[0],f.method(c),'paired')
def log(msg):
    line=time.strftime('%F %T KST')+' | E281 '+msg
    print(line,flush=True)
    with (ROOT.parent/'RESEARCH.log').open('a') as stream:print(line,file=stream)

def frozen():
    v=[];centers=[];goal=[];refs=[]
    for c in CELLS:
        with np.load(old.path(c)) as z:
            np.testing.assert_array_equal(z['cell'],c)
            v.append(z['velocity'].mean(0)[1])
            centers.append(z['Train_center'][0])
            goal.append(z['Train_truth'])
            ref=[]
            for name in ['ASTEROIDFull_ID','DPTFull_ID']:
                pred=z[name+'_center'][:,:,1,:2]
                ref.append(float(np.square(pred-z[name+'_truth'][:,:2]).mean()))
            refs.append(ref)
    assert all(np.array_equal(g,goal[0]) for g in goal)
    v=np.array(v)
    i,j=np.array([(a,b) for a,b in itertools.combinations(range(27),2)
                   if np.sum(np.array(CELLS[a])!=CELLS[b])==1]).T
    choices=[]
    for score in (v.mean(1),v[:,:2].mean(1)):
        w=np.zeros((len(i),27))
        w[np.arange(len(i)),i]=.5+.5*np.sign(score[j]-score[i])
        w[np.arange(len(i)),j]=1-w[np.arange(len(i)),i]
        choices.append(w)
    A,G=choices
    assert A.shape==(81,27) and (A!=G).any(1).sum()==18
    return A-G,np.stack(centers),goal[0],np.mean(refs,axis=0)

def meta():
    src=REPO/'src/icrl_bench'
    files=[PLAN,Path(__file__),P/'loss_rank.py',P/'fm_factor.py',P/'training_hit.py',P/'shape_publish.py',
      old.D/'manifest.json',old.D/'check.json',old.D/'statistics.json',REPO/'tools/run_crax_multitask_posterior.py',
      src/'pipelines/crax_posterior.py',src/'context/native_latent_teacher.py',src/'envs/crax/scenarios.py',
      TEACHER/'policy.msgpack',TEACHER/'fit.json',TEACHER/'config.json',h.DATA,h.DATA.parent/'split.json',h.ARCH/'split.json']
    files.extend(old.path(c) for c in CELLS)
    files.extend(f.model(c) for c in CELLS)
    return dict(experiment_id='E281',attempt=1,comparison_suite='archive_transfer',comparison_variable='frozen_split',
        baseline='E280 Train',methods=['A','G'],models=[list(c) for c in CELLS],seeds=[45,46,47],collector_seed=42,
        K=20,H=75,retained_history=True,eval_seed=ES,train_seed=h.ES,bootstrap_seed=BS,choices=frozen()[0].tolist(),
        training_budget='frozen E279, no updates',evaluation_protocol='E30 val first hit pre/post, E280 locked train choices',
        expected=27,eligible=[580,75],tags=['icrl-comparison','diagnostic','E281','archive_transfer'],
        trigger='27 validated arrays and archived action replay verified',template='paired goal MSE and risk MSE by split',
        sha256={str(t.relative_to(REPO)):digest(t) for t in files})

def guard(full=False):
    if paused(D):raise SystemExit(8)
    old.guard()
    if full:
        old.guard(True)
        assert digest(PLAN)==digest(D/'registered.md') and read(D/'manifest.json')==meta()

def replay(x,valid,layout,keys,split):
    import jax,jax.numpy as j
    from icrl_bench.pipelines import crax_posterior as m
    from icrl_bench.context import native_latent_teacher as T
    from icrl_bench.artifacts import restored
    ck=TEACHER/'policy.msgpack'
    record=read(TEACHER/'fit.json')
    assert digest(ck)==record['sha256']==read(h.ARCH/'fit.json')['teacher_sha256']
    p=restored(ck)
    cfg=T.TaskSettings(**record['settings'])
    @jax.jit
    def actor(public,table,k1,k2):
        n=len(public)
        z=T.encode_context(p,table,cfg)
        ids=jax.random.randint(k1,(n,188,1),0,1024)
        code=z[ids[:,j.arange(1499)//8,0]]
        mu,ls=T.action_from_code(p,public,code,cfg)
        rng=jax.random.fold_in(k2,54)
        eps=jax.vmap(lambda t:jax.random.normal(jax.random.fold_in(rng,t),(n,2)))(j.arange(1499))
        return j.tanh(mu+j.exp(ls)*eps.transpose(1,0,2))
    pos=0
    err=np.zeros(len(x),float)
    for batch,n in enumerate([32]*25+[10,1,1]):
        guard()
        sl=slice(pos,pos+n)
        np.testing.assert_array_equal(keys[sl],jax.random.split(m.key(42,310,batch),n))
        world=m.release.point_layouts(np.random.default_rng([42,310,batch]),n,-.5)
        np.testing.assert_array_equal(layout[sl],world)
        table=m.release.point_layouts(np.random.default_rng([42,311,batch]),1024,-.5)
        predicted=actor(x[sl,:-1,:26],j.asarray(table.reshape(1024,18)/1.5),m.key(42,312,batch),m.key(42,312,batch))
        distance=np.abs(np.asarray(predicted)-x[sl,1:,32:])
        err[sl]=np.where(valid[sl,1:,None],distance,0).max((1,2))
        pos+=n
    assert pos==812
    stats={}
    for k in ('train','val'):
        ids=split[k]
        stats[k]=dict(rows=int(valid[ids,1:].sum()),maximum=float(err[ids].max()))
        assert stats[k]['maximum']<=.0002,stats
    return stats

def panels():
    split=read(h.ARCH/'split.json')
    assert split==read(h.DATA.parent/'split.json')
    order=np.random.default_rng([42,20267800]).permutation(812)
    np.testing.assert_array_equal(order,split['train']+split['val']+split['test'])
    assert [len(split[k]) for k in ['train','val','test']]==[648,82,82]
    with np.load(h.DATA) as z:
        x,v,w,s=[z[k] for k in ('frames','valid','layout','seeds')]
    for a in (w,s,x):assert len(set(f.sha(b) for b in a))==812
    assert v.sum()==999425
    np.testing.assert_array_equal(v,np.arange(1500)[None,:]<v.sum(1)[:,None])
    stats=replay(x,v,w,s,split)
    if (D/'replay.json').exists():assert read(D/'replay.json')==stats
    else:write(D/'replay.json',**stats)
    log('training/validation collection action reconstruction contrast '+str(stats))
    def build(k,n):
        ids=np.array(split[k])
        hit=(x[ids,:,27]==1)&v[ids]
        ids=ids[hit.any(1)]
        assert len(ids)==n
        first=(x[ids,:,27]==1).argmax(1)
        assert np.all(first>=1) and np.all(x[ids,first,29]==1)
        a=x[ids]
        seq=np.zeros_like(a)
        seq[:,:-1,:27]=a[:,:-1,:27]
        seq[:,:-1,27:]=a[:,1:,:][:,:,[32,33,30,31,28,29,27]]
        seq[np.arange(1500)>=first[:,None]]=0
        assert np.all(seq[:,:,-1].sum(1)==1)
        return ids,first,seq,w[ids].reshape(n,18)/np.float32(1.5)
    return build('train',580),build('val',75)

def predict(net,p,data,seed,limit=None):
    from prefix_world import key
    ids,first,seq,_=data
    count=limit or len(ids)
    y=np.empty((count,2,32,18),np.float32)
    for i in range(0,count,32):
        guard()
        r=np.minimum(np.arange(i,i+32),count-1)
        b=min(count-i,32)
        for step in (0,1):
            l=(first[r]-1+step).astype('i')
            a=np.where(np.arange(1500)[None,:,None]<l[:,None,None],seq[r],0)
            assert np.all(a[:,:,-1].sum(1)==step)
            y[i:i+b,step]=np.asarray(net(p,a,l,key(seed,i)))[:b]
    assert np.isfinite(y).all()
    return y

def validate(c,file,data):
    ids,first,_,truth=data
    with np.load(file) as z:
        for k,v in dict(ids=ids,first=first,truth=truth,cell=c,protocol=digest(PLAN),model=digest(f.model(c)),seed=ES).items():
            np.testing.assert_array_equal(z[k],v)
        assert 0<=z['train_check']<=.0002
        y=z['draws']
    assert y.shape==(75,2,32,18) and np.isfinite(y).all()
    return y.mean(2,dtype=float)

def analyze(w,z,y):
    sq=(z-y[:,None,:])**2
    err=np.stack((sq[...,:2].mean(-1),sq[...,2:].mean(-1)),-1)
    goal=w@err[:,:,1,0]
    per=goal.mean(0)
    stat=dict(means=err.mean((0,1)).tolist(),R=float(per.mean()),wins=int((goal.mean(1)>0).sum()),
              losses=int((goal.mean(1)<0).sum()),by_pair=goal.mean(1).tolist())
    return stat,per,err.mean(1)

def verdict(lo,hi,t):
    if lo>=t/2:return 'at least half retained with the same collector'
    if hi<t/2:return 'under half even with the same collector'
    return 'transfer on hold'

def finish(w,train,y,val,vy,refs):
    a,_,u=analyze(w,train,y)
    b,per,v=analyze(w,val,vy)
    np.testing.assert_allclose(a['R'],read(old.D/'statistics.json')['main']['panels']['Train']['after'][0],atol=1e-12)
    assert a['wins']==18
    ix=np.random.default_rng(BS).integers(len(per),size=(10000,len(per)))
    lo,hi=np.quantile(per[ix].mean(1),[.025,.975])
    dec=verdict(lo,hi,a['R'])
    gap=b['means'][1][0]-a['means'][1][0]
    rules='Collection [mixed · includes heuristic]. [heuristic] Teacher codes of 1024 training-distribution maps independent of the actual map were sampled uniformly and held in global 8-step units. [heuristic] Only in the diagnostic, the 81 pairs differing in one training random seed were selected toward the lower velocity loss right after training on all 18 coordinates (A) or the 2 goal coordinates (G). Ties are averaged uniformly, and the 63 pairs with the same selection are included as difference 0.'
    lines=['# E281 · Rank transfer on same-collector validation maps in DarkPoint','','[Before/after per model](E281/cells.md) · [Action verification](E281/replay.json) · [Design](E281/registered.md)','',rules,'',
        'Offline diagnostic. E30 collection 42, training sample key 2026141278, validation 2026141281, K20 H75 history kept. All 27 combinations of E279 frozen FM 45–47. [ground-truth reference] Scored on actual xy/1.5; goal and hazard are the centered MSE over 2 and 16 coordinates respectively. The last action is [unverified] because there is no next row. Hazard error is not actual cost.',
        '',f"Training T {a['R']:+.7f}, half {a['R']/2:+.7f}. Validation R {b['R']:+.7f} [{lo:+.7f}, {hi:+.7f}]. R is the just-after goal MSE A−G. The 95% interval from resampling validation maps fixes the models and the training baseline.",
        '', '|Split|First-success maps|Goal just before|Just after|Change|Hazard just before|Just after|Change|Discordant pairs G/A better|','|---|---|---|---|---|---|---|---|---|---|']
    def row(e):
        (g,h),(x,y)=e
        return '|'.join(f'{r:.7f}' for r in [g,x,x-g,h,y,y-h])
    for name,n,s in [('training','580/648',a),('validation','75/82',b)]:
        lines.append(f"|{name}|{n}|"+row(s['means'])+f"|{s['wins']}/{s['losses']}|")
    lines+=['',f'Mean just-after goal error over 27 models, validation−training {gap:+.7f}. On the different maps and different-collector ID histories of E280 the means were ASTEROIDFull {refs[0]:.7f}, DPTFull {refs[1]:.7f}. No verdict is made on the causal effect of the collection scheme.',
            '', 'This validation split was reused in other past diagnostics. The practical threshold and stop-scaling-up verdict of E280 are kept. No new policy training or rollouts.']
    entries=[]
    table=['# E281 · Centered MSE before and after first success per model','',rules,'','[ground-truth reference] The original map coordinates were used for scoring.','',
      '|Init/query/noise|Split|Goal just before|Just after|Change|Hazard just before|Just after|Change|','|---|---|---|---|---|---|---|---|']
    for n,c in enumerate(CELLS):
        rows=[dict(phase=t) for t in range(2)]
        for name,values in [('Train',u[n]),('Val',v[n])]:
            table.append('|'+ '/'.join(map(str,c))+'|'+name+'|'+row(values)+'|')
            for t in range(2):
                for j,k in enumerate(('goal','risk')):rows[t][name+'/'+k+'_mse']=float(values[t,j])
        cfg,_=package('E281','Archive transfer','E280 Train',f.method(c),c[0],rows,K=20,H=75,query_seed=c[1],noise_seed=c[2],
                      eval_seed=ES,train_eval_seed=h.ES,collector_seed=42,retained_history=True)
        cfg['config'].update(comparison_suite='archive_transfer',comparison_variable='frozen_split')
        entries.append((cfg,rows))
    (D/'cells.md').write_text('\n'.join(table)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    write(D/'statistics.json',verdict=dec,train=a,val=b,bounds=[lo,hi],gap=gap,refs=refs.tolist(),replay=digest(D/'replay.json'))
    report('E281',lines,dec,list(map(path,CELLS)),lambda:entries)
    log(dec)

def pipeline():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(True)
        w,train,y,refs=frozen()
        tr,va=panels()
        np.testing.assert_array_equal(y,tr[3])
        from prefix_run import load_model
        net=h.prev.prepare_estimators()['FM']
        values=[]
        for i,c in enumerate(CELLS):
            guard()
            dest=path(c)
            if not dest.exists():
                p=load_model(f.model(c),f.PLAN)
                check=predict(net,p,tr,h.ES,32).mean(2,dtype=float)
                diff=float(np.abs(check-train[i,:32]).max())
                assert diff<=.0002
                draws=predict(net,p,va,ES)
                tmp=D/(dest.name+'.part.npz')
                write(tmp,cell=c,ids=va[0],first=va[1],truth=va[3],protocol=digest(PLAN),model=digest(f.model(c)),
                      seed=ES,train_check=diff,draws=draws)
                validate(c,tmp,va)
                tmp.replace(dest)
            values.append(validate(c,dest,va))
            print(time.strftime('%T'),c,len(values),flush=True)
        guard(True)
        assert set(map(path,CELLS))==set((ROOT/'raw').glob('E281-*.npz'))
        if (D/'check.json').exists():
            assert read(D/'check.json')['sha256']=={path(c).name:digest(path(c)) for c in CELLS}
        else:finish(w,train,y,np.stack(values),va[3],refs)
        guard()
        try:subprocess.run([sys.executable,__file__,'sync'],timeout=180,check=True)
        except Exception:traceback.print_exc()
        guard(True)
        from finalize import finalize
        finalize('E281','E281')
        log('publication complete')

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='register':
        guard();old.guard(True)
        assert not list((ROOT/'raw').glob('E281-*.npz'))
        record=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**record)
    elif arg=='pipeline':pipeline()
    elif arg=='sync':
        from length_finish import pending,publish
        publish([e for e in read(D/'entries.json') if pending(e)])
    else:raise ValueError(arg)
