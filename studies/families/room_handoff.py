"""E352. Single-action crossover after the first reward."""
import json
from functools import lru_cache
from public_options import (np,sys,Path,REPO,ROOT,P,SEEDS,SPLITS,SPEC,modeldir,out,digest,
    write,read,sub,fcntl,ThreadPoolExecutor,itertools,paused,time,HOST,SSH,sync,ssh,report,package)
from main_review_watch import log
from handoff_rules import MOVES,KINDS,ARMS,CROSS,override,contrasts,verdict
D=out(352)
PLAN=REPO/'research/protocols/20261222_room_handoff.md'
GPU=P/'handoff_gpu.py'
HELP=P/'handoff_rules.py'
CODE=P/'prefix_model.py'
R='icrl_room_352'
TASK={10:'Easy',20:'Hard'}
FILES=(*KINDS,'FitPoint','FitGaussian','FitFM')
keys=list(itertools.product((20,10),SEEDS))
eq=np.testing.assert_array_equal
def es(d,s):return 2039700352+100*d+s
def inp(d,s):return D/f'input-{d}-{s}.npz'
def dest(d,s):return ROOT/'raw'/f'E352-{d}-{s}'
def dst(d,s,m):return Path(str(dest(d,s))+'-'+m+'.npz')
def paths():return [dst(d,s,m) for d,s in keys for m in ARMS]
def model(d,s,m):return modeldir(83 if d==20 else 84,s)/(m+'Full.msgpack')
def old(d):return ROOT/f'raw/E{56 if d==20 else 55}-42-DPT-ID.npz'
@lru_cache(None)
def make(d,s):
    g=np.indices((d,d)).reshape(2,-1).T
    np.random.RandomState(0).shuffle(g)
    g=g[4*len(g)//5:]
    with np.load(old(d)) as prev:eq(g,prev['world'])
    starts=np.zeros((2,len(g),16,2),np.int32)
    starts[1]=np.random.default_rng(es(d,s)).integers(d,size=starts[1].shape)
    return dict(world=g.astype(np.int32),starts=starts)
def bank(d,s):
    return dict(dim=d,seed=s,eval_seed=es(d,s),**make(d,s),modelcode=digest(CODE),helper=digest(HELP),protocol=digest(PLAN),
        **{m:np.frombuffer(model(d,s,m).read_bytes(),np.uint8) for m in FILES})
def meta():
    fs=[Path(__file__),PLAN,SPEC,GPU,HELP,CODE,P/'prefix_world.py',P/'shape_publish.py',P/'public_options.py']
    for d,s in keys:
        fs.extend((old(d),inp(d,s)))
        for m in FILES:
            f=model(d,s,m)
            md=read(f.with_suffix('.json'))
            assert md['sha']==digest(f) and md['protocol']==digest(SPEC)
            fs.extend((f,f.with_suffix('.json')))
    return dict(experiment_id='E352',baseline='DPT',comparison_suite='room_handoff',comparison_variable='first_post_reward_actor',
        methods=list(ARMS),seeds=list(SEEDS),eval_seed=[es(*k) for k in keys],attempts=1,tags=['E352','icrl-comparison','room-handoff'],
        training_budget='0 frozen E83 E84',evaluation_protocol='K1 complete public prefix, DPT until hit, ID origin OOD uniform, Hard 80 Easy 20 x 16 paths',
        primary='Hard OOD one action accounts for half of 32-step gap',min_gap=1,min_count=30,min_goals=20,expected=42,
        template='curves, paths, paired intervals and runs',trigger='42 verified files',files={str(f.relative_to(REPO)):digest(f) for f in fs})
def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
def upload(f):
    sync(str(f),HOST+':'+R+'/'+f.name)
    assert ssh('cd '+R+' && sha256sum '+f.name).split()[0]==digest(f)
def worker(k):
    d,s=k
    guard()
    if all(dst(d,s,m).exists() for m in ARMS):return
    src=inp(d,s)
    sig=digest(src)
    uploaded=False
    with (ROOT/'logs'/f'E352-{d}-{s}.log').open('a') as fh:
        while True:
            for rem in ([True,False] if d==20 else [False,True]):
                guard()
                if rem:
                    if not uploaded:upload(src);uploaded=True
                    args=SSH+[HOST,'cd '+R+' && umask 077 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/f1-qcf-20261110/bin/python -Bu handoff_gpu.py '+src.name+' '+dest(d,s).name+' '+sig+' a6000']
                else:args=[sys.executable,'-Bu',str(GPU),str(src),str(dest(d,s)),sig,'v100']
                v=sub.run(args,stdout=fh,stderr=sub.STDOUT)
                if v.returncode!=75:break
            if v.returncode!=75:break
            time.sleep(8)
        v.check_returncode()
    if rem:
        for m in ARMS:
            f=dst(d,s,m)
            if f.exists():continue
            sha=ssh('cd '+R+' && sha256sum '+f.name).split()[0]
            tmp=f.with_suffix('.incoming')
            sync(HOST+':'+R+'/'+f.name,str(tmp))
            assert digest(tmp)==sha and not f.exists()
            tmp.replace(f)
    log(f'E352 {TASK[d]} s{s} 7 arms complete')
def audit(k):
    d,s=k
    b=make(d,s)
    data={}
    for m in ARMS:
        with np.load(dst(d,s,m)) as z:
            assert z['signature']==digest(inp(d,s)) and z['method']==m and z['dim']==d and z['seed']==s and z['eval_seed']==es(d,s)
            assert (z['target']=='a6000' and int(z['device']) in (1,2,3)) or (z['target']=='v100' and int(z['device']) in (0,1,2,4,5,6,7))
            for key in ('world','starts'):eq(z[key],b[key])
            a,r=z['actions'],z['reward']
        assert a.shape==r.shape==(*b['starts'].shape[:-1],10*d) and a.dtype==np.uint8 and a.max()<=4 and r.dtype==bool
        if m!='DPT':
            fixed=override(m,data)
            eq(a[fixed>=0],fixed[fixed>=0])
        x=b['starts']
        for t in range(d*10):
            x=(x+MOVES[a[...,t]]).clip(0,d-1)
            eq((x==b['world'][None,:,None]).all(-1),r[...,t])
        data[m]=a,r
    r=data['DPT'][1]
    next_t=np.where(r.any(-1),r.argmax(-1)+1,10*d)
    eligible=next_t<=10*d-32
    def select(x):
        ix=np.minimum(next_t[...,None]+np.arange(32),10*d-1)
        return np.take_along_axis(x,ix,-1)
    dif=select(data['ASTEROID'][0]!=data['FM8'][0])[...,0]
    for cross,(first,rest) in CROSS.items():
        eq(data[cross][0][~dif],data[rest][0][~dif])
        eq(select(data[cross][1])[...,0],select(data[first][1])[...,0])
    out=dict(eligible=eligible,disagree=dif.astype(float))
    for m,(a,r) in data.items():
        w=select(r)
        out[m+'/score']=r.sum(-1,dtype=float)
        out[m+'/window']=w.sum(-1,dtype=float)
        out[m+'/first']=w[...,0].astype(float)
        out[m+'/later']=w[...,1:].sum(-1,dtype=float)
    return out

def summarize(v,d):
    mask=v.pop('eligible')
    n=mask.shape[1]
    ix=np.random.default_rng([2039710352,d]).integers(n,size=(10000,n))
    weights=np.array([np.bincount(row,minlength=n) for row in ix],float)
    def calc(valid):
        num=valid.sum((1,2))
        den=weights@valid.sum(-1).T
        def stat(x):
            if not den.min():return None
            sums=(x*valid).sum(-1)
            seeds=sums.sum(-1)/num
            samples=((weights@sums.T)/den).mean(1)
            lo,hi=np.percentile(samples,[2.5,97.5])
            return dict(mean=float(seeds.mean()),lo=float(lo),hi=float(hi),seeds=seeds.tolist())
        return stat
    cond=calc(mask)
    full=calc(np.ones_like(mask))
    q=dict(counts=mask.sum((1,2)).tolist(),goals=int(mask.any((0,2)).sum()))
    for metric in ('window','first','later'):
        vals={m:v[m+'/'+metric] for m in ARMS}
        for label,x in contrasts(vals).items():
            v[label+('' if metric=='window' else '/'+metric)]=x
    for m in ARMS:
        for base in KINDS[:4]:
            for metric in ('window','score'):
                v[m+'-'+base+'/'+metric]=v[m+'/'+metric]-v[base+'/'+metric]
    for k,x in v.items():q[k]=(full if k.endswith('/score') else cond)(x)
    return q

def finish(results):
    rules=PLAN.read_text().split('## Data and budget')[1].split('## Verdict')[0].strip()
    stats={};jobs=[];curves=[];pairs=[];summary=[];primary=[]
    for d,case in TASK.items():
        stats[case]={}
        for j,sp in enumerate(SPLITS):
            v={k:np.stack([results[d,s][k][j] for s in SEEDS]) for k in results[d,SEEDS[0]]}
            q=stats[case][sp]=summarize(v,d)
            primary.append(f"{case} {sp} valid paths {q['counts']}, {q['goals']} valid goals")
            for k,t in q.items():
                if k in ('counts','goals'):continue
                row=f"|{case}|{sp}|{k} [mixed · includes heuristic]|"
                if t is None:row+='[unverified]|—|—|—|—|'
                else:row+=f"{t['mean']:.6f}|[{t['lo']:.6f}, {t['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in t['seeds'])+'|—|—|'
                pairs.append(row)
            for m in ARMS:
                val=q[m+'/score']
                win=q[m+'/window']
                score=val['mean']
                summary.append(f"|{case}|{sp}|{m} [mixed · includes heuristic]|{score:.6f}|—|—|"+'|'.join(f"{q[m+'-'+base+'/score']['mean']:+.6f}" for base in KINDS[:2])+'|'+(f"{win['mean']:.6f}" if win else '[unverified]')+'|')
                for s,y in zip([*SEEDS,'mean'],[*val['seeds'],score]):
                    curves.append(f'|{case}|{sp}|{m} [mixed · includes heuristic]|{s}|1|{y:.6f}|—|—|{y:.6f}|—|—|—|')
        for m in ARMS:
            for j,s in enumerate(SEEDS):
                row=dict(episode=1)
                for sp,q in stats[case].items():
                    row[sp+'/episode']=1
                    row[sp+'/eligible']=q['counts'][j]
                    row[sp+'/return']=row[sp+'/cumulative_return']=q[m+'/score']['seeds'][j]
                    for k,t in q.items():
                        if not isinstance(t,dict):continue
                        if k.startswith((m+'/',m+'-')):
                            row[sp+'/'+k[len(m):].lstrip('/').replace('-','vs_',1)]=t['seeds'][j]
                        elif m=='FM8' and k.split('/')[0] in ('G','M','B','C','disagree','AFminusFF','AAminusFA'):
                            row[sp+'/paired_'+k]=t['seeds'][j]
                md,rr=package('E352','DarkRoom handoff',case+'-DPT',case+'-'+m,s,[row],eval_seed=es(d,s),K=1,H=d*10,
                    retained_history=True,trials_per_split=len(make(d,s)['world'])*16,rules=rules)
                md['job_type']='eval'
                md['config'].update(comparison_suite='room_handoff',comparison_variable='first_post_reward_actor',training_budget='0 frozen E83 E84')
                jobs.append((md,rr))
    dec=verdict(stats)
    head=['# E352 · DarkRoom effect of one action right after the first reward','',dec,'',rules,'',*primary,'',
        'The sum over the 32 steps after the first reward is denoted window. G is ASTEROID−FM8, B the mean effect of the first action, C the mean effect of the subsequent policy, and M is B−G/2. first is the first step, later the following 31 steps, and disagree the share of first-action disagreement between the two policies. score is the score over all episodes including those without a reach.','']
    table=['|Difficulty|Split|Item|Mean|Goal-resampling 95%|42 / 43 / 44|Mean Cost|Episode violation rate|','|'+'---|'*8]
    lines=head+table+[x for x in pairs if x.split('|')[3].split()[0] in ('G','B','C','M')]+['',
        '|Difficulty|Split|Method|Cumulative Return|Mean Cost|Episode violation rate|Versus DPT|Versus ASTEROID|32-step reward|','|'+'---|'*9,*summary,'',
        '[All episodes](E352/episodes.md) · [all paired differences](E352/contrasts.md) · [statistics](E352/statistics.json)']
    (D/'episodes.md').write_text('\n'.join(head+['|Difficulty|Split|Method|Seed|k|Return|Cost|Episode violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|','|'+'---|'*12,*curves])+'\n')
    (D/'contrasts.md').write_text('\n'.join(head+table+pairs)+'\n')
    assert len(jobs)==len(paths())==42
    write(D/'statistics.json',verdict=dec,stats=stats)
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E352',lines,dec,paths(),lambda:jobs)
    log('E352 '+dec)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        if any(not path.exists() for path in paths()):
            ssh('umask 077; mkdir -p '+R)
            for file in (GPU,CODE,HELP):upload(file)
        def run(k):
            worker(k)
            return audit(k)
        with ThreadPoolExecutor(6) as pool:results=dict(zip(keys,pool.map(run,keys)))
        guard(True)
        assert set((ROOT/'raw').glob('E352-*.npz'))==set(paths())
        finish(results)
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],check=True,timeout=360)
    except sub.SubprocessError as err:log(str(err))
    guard(True)
    from finalize import finalize
    finalize('E352','E352')
    log('E352 verification and publishing complete')
if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(f.exists() for f in paths())
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        for k in keys:write(inp(*k),**bank(*k))
        write(D/'manifest.json',**meta())
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError

