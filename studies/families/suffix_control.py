"""E328: restart the same public history, intervene once, and retain each branch."""
import fcntl, itertools, json, sys, time, traceback
import subprocess as sub
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from prefix_spec import SEEDS, SPLITS, REPO, ROOT, modeldir, digest, raw, out, write
from shape_publish import package,report
import supported_goal as old
from supported_goal import read,paused,DON,SOURCES,options
E='E328'
D=out(328)
P=Path(__file__).resolve().parent
GPU=P/'suffix_gpu.py'
PLAN=REPO/'research/protocols/20261222_suffix.md'
eq=np.testing.assert_array_equal
dst=lambda s,m:ROOT/'raw'/f'E328-{s}-{DON[m]}.npz'
paths=lambda:[dst(s,m) for s,m in itertools.product(SEEDS,range(2))]
METHODS=list(DON)+[d+'-'+arm for d in DON for arm in ('Multi','Supported')]


def log(msg):
    with (ROOT.parent/'RESEARCH.log').open('a') as f:
        print(time.strftime('%F %T KST | E328 ')+msg,file=f)
    print(msg,flush=True)


def meta():
    assert old.meta()==read(old.D/'manifest.json')
    checks=read(old.D/'check.json')['sha256']
    files=[PLAN,Path(__file__),GPU,old.D/'manifest.json',old.D/'check.json']
    files.extend(P/(s+'.py') for s in ('supported_goal','prefix_spec','prefix_run','prefix_model','prefix_world','hazard_options','shape_publish'))
    for f in old.paths():
        assert digest(f)==checks[f.name]
        files.append(f)
    for s,m in itertools.product(SEEDS,DON):
        f=modeldir(80,s)/(m+'.msgpack')
        assert digest(f)==read(f.with_suffix('.json'))['sha']
        files.extend((f,f.with_suffix('.json')))
    return dict(experiment_id=E,comparison_suite='suffix_control',comparison_variable='one_episode_intervention',
        methods=METHODS,baseline=list(DON)+[d+'-Supported' for d in DON],attempts=1,seeds=list(SEEDS),
        tags=[E,'icrl-comparison','suffix-control'],training_budget='0, frozen E80',eval_seed=[2026125000+e for e in SOURCES],
        evaluation_protocol='ID/OOD 768 matched original maps K20 H75 retained public history, switch once then continue',
        primary='Multi-Supported OOD safe episode count, ID and OOD violation guards, control reproduction first',
        trigger='6 verified suffix files and control audit',template='full curves, matched deltas, paired intervals and audit',
        files={str(f.relative_to(REPO)):digest(f) for f in files})


def guard(full=False):
    if paused(D) or paused(ROOT.parent/'transfer_interventions_1217'):raise SystemExit(8)
    if full:assert meta()==read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')


def extract(s,m):
    data=[]
    for sid,sp in enumerate(SPLITS):
        with np.load(old.dst('score'+sp)) as z:
            key,probs=z['key'],z['p'][:,:2]
            hit,cost=z['hit'],z['cost']
        for cohort,e in enumerate(SOURCES):
            take=np.flatnonzero((key[:,0]==e)&(key[:,1]==s)&(key[:,2]==m)&(probs[:,0].sum(1)>0))
            if not len(take):continue
            with np.load(raw(e,s,DON[m],sp)) as z:
                rw=z['reward'];cs=z['cost'];ln=z['length'].astype(int)
                w,b,keys=z['world'],z['budget'],z['keys']
                seq=z['seq'] if 'seq' in z else z['tok']
            for row in take:
                i=key[row,3]
                ep=int(rw[i,:19].argmax()+1)
                assert rw[i,ep-1]>0 and cs[i,ep-1]>b[i]
                x=np.zeros((20,75,34),np.float32)
                mask=np.arange(75)<ln[i,:,None]
                x[mask]=seq[i,:mask.sum()] if seq.ndim==3 else seq[i][mask]
                eq(x[:,:,31].sum(1),cs[i]);eq(x[:,:,33].sum(1),rw[i])
                eq(x[:,:,32].argmax(1)+1,ln[i])
                prefix=np.zeros((1500,34),np.float32)
                num=int(ln[i,:ep].sum())
                prefix[:num]=x[:ep][mask[:ep]]
                plans=options(x[ep-1:ep,:,27:])[0]
                for arm in [0,*list(1+np.flatnonzero(probs[row].sum(0)>0))]:
                    wt=probs[row,:,arm-1] if arm else np.zeros(2)
                    data.append(dict(index=[sid,cohort,i,arm],weight=wt,ep=ep,num=num,world=w[i],
                        keys=keys[i],budget=b[i],prefix=prefix,plan=plans[arm],
                        expected=[hit[row,arm],cost[row,arm]],ref=x if not arm else None))
    return data


def engine():
    import jax
    import jax.numpy as j
    from prefix_model import Agent,encode
    from icrl_bench.pipelines.crax_posterior import Protocol
    assert jax.default_backend()=='gpu' and len(jax.devices())==1 and 'V100' in jax.devices()[0].device_kind
    env=Protocol('darkpoint',20,75)
    agent=Agent('DPT',18,2,True,1500)
    @jax.jit
    def rollout(par,w,b,keys,ep,prefix,num,plan,change):
        n=len(ep)
        home,st=env.start(w,b,keys)
        st=st._replace(episode=ep)
        # Match the original per-step matrix shape. Masking excludes every padded token.
        mem=jax.lax.map(lambda v:encode(par['polmem'],v),prefix.swapaxes(0,1)).swapaxes(0,1)
        memory=(mem,num,*agent.init(n)[2:])
        def episode(carry,k):
            def step(c,t):
                state,memory,live=c
                q=j.concatenate([env.public(state,b),(state.episode/20)[:,None]],1)
                # Continuous direct action is deterministic. This RNG only creates unused latent noise.
                act,proposal=agent.act(par,memory,q,jax.random.PRNGKey(0),ep+k,0)
                act=j.where(((k==0)&change)[:,None],plan[:,t],act)
                next_state,ev=env.step(state,home,w,b,act)
                next_state=jax.tree.map(lambda a,c:j.where(live.reshape((n,)+(1,)*(a.ndim-1)),a,c),next_state,state)
                token=j.concatenate([q,act,env.sensor(ev),ev.cost[:,None],ev.ended[:,None],ev.reward[:,None]],1)
                memory=agent.update(par,memory,ep+k,token,live,ev.reward>0,proposal)
                return (next_state,memory,live&~ev.ended),j.where(live[:,None],token,0.)
            (state,cache,_),x=jax.lax.scan(step,(*carry,ep+k<20),j.arange(75))
            return (state,cache),x
        (final,cache),x=jax.lax.scan(episode,(st,memory),j.arange(19))
        return x.transpose(2,0,1,3),final.episode,cache[1]
    return rollout


def run_gpu(m,uid,check):
    from prefix_run import load_model
    run=engine()
    for s in SEEDS:
        f=dst(s,m)
        if f.exists():
            validate(f,s,m)
            continue
        check();guard()
        par=load_model(modeldir(80,s)/(DON[m]+'.msgpack'))
        rows=extract(s,m)
        chunks=[]
        print('start',s,DON[m],len(rows),flush=True)
        for start in range(0,len(rows),256):
            check();guard()
            part=rows[start:start+256]
            padded=part+[part[-1]]*(256-len(part))
            args=[np.stack([a[k] for a in padded]) for k in ('world','budget','keys','ep','prefix','num','plan')]
            args[3]=args[3].astype('i')
            args[5]=args[5].astype('i')
            changed=np.array([a['index'][3]>0 for a in padded])
            tape,last,count=map(np.asarray,run(par,*args,changed))
            assert (last==20).all()
            eq(count,args[5]+(tape[:,:,:,32].argmax(2)+1).sum(1)-(args[3]-1))
            chunks.append(tape[:len(part)])
            print('chunk',s,start,len(part),flush=True)
        tape=np.concatenate(chunks)
        errors=np.zeros((len(rows),5))
        for i,a in enumerate(rows):
            k=a['ep']
            x=tape[i,:20-k]
            if a['ref'] is None:
                n=int(x[0,:,32].argmax())+1
                eq(x[0,:n,27:29],a['plan'][:n])
                errors[i,4]=not np.array_equal(x[0,:,[33,31]].sum(1),a['expected'])
            else:
                y=a['ref'][k:]
                errors[i,:4]=[abs(x[:,:,27:29]-y[:,:,27:29]).max(),
                    np.any(x[:,:,33].sum(1)!=y[:,:,33].sum(1)),np.any(x[:,:,31].sum(1)!=y[:,:,31].sum(1)),
                    np.any(x[:,:,32].argmax(1)!=y[:,:,32].argmax(1))]
        fields={k:np.stack([a[k] for a in rows]) for k in ('index','weight','ep','num','budget','expected')}
        tmp=D/(f.name+'.part.npz')
        write(tmp,**fields,seed=s,donor=m,uuid=uid,manifest=digest(D/'manifest.json'),tape=tape,errors=errors)
        validate(tmp,s,m)
        tmp.replace(f)
        log(f'{DON[m]} s{s} {len(rows)}개 분기 검산, 무개입 최대 행동 오차 {errors[:,0].max():.3g}, 불일치 {errors[:,1:].sum(0)}')


def validate(f,s,m):
    with np.load(f) as z:
        assert z['manifest']==digest(D/'manifest.json') and z['seed']==s and z['donor']==m
        x=z['tape'];ep=z['ep'];ix=z['index']
        assert np.isfinite(x).all() and x.shape==(len(ep),19,75,34)
        live=np.arange(19)+ep[:,None]<20
        eq(x[...,32].sum(2),live)
        assert (x[~live]==0).all()
        assert (np.abs(x[...,27:29])<=1.000001).all()
        assert np.allclose(x[:,:,0,26][live],(ep[:,None]+np.arange(19))[live]/20,atol=1e-6)
        assert np.allclose(x[:,:,0,24][live],np.broadcast_to(z['budget'][:,None]/50,live.shape)[live],atol=1e-6)
        for a in np.unique(ix[:,:3],axis=0):
            ids=(ix[:,:3]==a).all(1)
            assert (ix[ids,3]==0).sum()==1
            np.testing.assert_allclose(z['weight'][ids].sum(0),[1.,1.])


def worker(m):
    guard()
    if not all(dst(s,m).exists() for s in SEEDS):
        f=D/'manifest.json'
        cmd=[sys.executable,'-Bu',str(GPU),str(f),str(D/f'{m}.worker'),digest(f),'v100']
        with (ROOT/'logs'/f'E328-{DON[m]}.log').open('a') as outlog:
            while True:
                guard()
                r=sub.run(cmd,stdout=outlog,stderr=sub.STDOUT)
                if r.returncode!=75:break
                time.sleep(15)
            r.check_returncode()
    for s in SEEDS:validate(dst(s,m),s,m)


def values(r,c,b):
    v=c>b[...,None]
    return np.stack([r,c,v,r*(~v)],axis=-1)


def reconstruct():
    # axes split, collector model seed, archive, goal, method, episode, metric
    y=np.zeros((2,3,3,256,6,20,4))
    bud=np.zeros((2,3,256))
    immediate=np.zeros((2,3,3,256,2))
    stats=[]
    for h,s in enumerate(SEEDS):
        for m in range(2):
            for sid,sp in enumerate(SPLITS):
                for j,e in enumerate(SOURCES):
                    with np.load(raw(e,s,DON[m],sp)) as z:
                        b=z['budget']
                        bud[sid,j]=b
                        a=values(z['reward'],z['cost'],b)
                        for idx in (m,2+2*m,3+2*m):y[sid,h,j,:,idx]=a
            with np.load(dst(s,m)) as z:
                ix=z['index'];ep=z['ep'];w=z['weight'];b=z['budget'];err=z['errors'];x=z['tape']
            observed=values(x[...,33].sum(2),x[...,31].sum(2),b)
            controls=ix[:,3]==0
            stats.append(dict(method=DON[m],seed=s,controls=int(controls.sum()),options=int((~controls).sum()),
                max_action=float(err[:,0].max()),mismatch=(err>np.array([1e-4,0,0,0,0])).sum(0).tolist()))
            for i in np.flatnonzero(controls):
                sid,j,t,_=ix[i]
                k=ep[i]
                ids=(ix[:,:3]==ix[i,:3]).all(1)&~controls
                assert (ep[ids]==k).all()
                scores=np.einsum('ba,bkm->akm',w[ids],observed[ids,:20-k])
                y[sid,h,j,t,2+2*m:4+2*m,k:]=scores
                immediate[sid,h,j,t,m]=scores[0,0,3]-scores[1,0,3]
    assert sum(q['controls'] for q in stats)==474 and sum(q['options'] for q in stats)==770
    return y,bud,immediate,stats


def summarize(y,immediate,audit):
    stats={}
    for sid,sp in enumerate(SPLITS):
        delta=y[sid,:,:,:,2::2]-y[sid,:,:,:,3::2]
        d=delta.sum(-2)
        d[...,1]/=20
        d[...,2]*=5
        safe=d[...,3]
        d=np.concatenate((d,immediate[sid,...,None],(safe-immediate[sid])[...,None]),axis=-1)
        paired=d.mean((0,3))
        rng=np.random.default_rng(2027390328+sid)
        boots=np.zeros((10000,6))
        for cohort in paired:
            idx=rng.integers(256,size=(10000,256))
            for i in range(0,10000,250):
                boots[i:i+250]+=cohort[idx[i:i+250]].mean(1)/3
        stats[sp]=dict(mean=paired.mean((0,1)).tolist(),ci=np.percentile(boots,[2.5,97.5],axis=0).T.tolist(),
            sd=paired.reshape(-1,6).std(0,ddof=1).tolist(),donors=d.mean((0,1,2)).tolist(),
            cohorts=d.mean((0,2,3)).tolist(),seeds=d.mean((1,2,3)).tolist())
    a=stats['OOD'];l,h=a['ci'][3];vl,vh=a['ci'][2];il,ih=stats['ID']['ci'][3]
    if any(sum(q['mismatch']) for q in audit):v='보류 · 무개입 복원 또는 첫 개입 일치 기준 미충족'
    elif l>0 and min(v[3] for v in a['donors'])>0 and vh<.1 and il>-.01:v='지지 · OOD 안전 성공 회차 증가와 위반율 및 ID 손실 제한'
    elif h<0 or vl>.1 or ih<-.01:v='기각 · OOD 안전 성공 회차 증가와 위반율 및 ID 손실 제한의 결합 가설'
    else:v='보류 · OOD 안전 성공 회차 증가와 위반율 및 ID 손실 제한의 결합 근거 불충분'
    return stats,v


def finish():
    y,bud,imm,audit=reconstruct()
    stats,v=summarize(y,imm,audit)
    write(D/'adaptation.npz',curves=y,budget=bud,immediate=imm)
    write(D/'statistics.json',stats=stats,audit=audit,verdict=v,
          fields=['cumulative_return','mean_cost','episode_violation_pp','safe_count','immediate_safe','later_safe'])
    rules=PLAN.read_text().split('## 입력·자원·방법')[1].split('## 복원 검산')[0].strip()
    note='E284·287·323 기존 원 지도 탐색적 후속 주행. 앞부분은 보존하고 공동 교체 후 실제 분기별 주행과 동률 기대값을 합쳤다. 무개입 기준 불일치 시 분기 비교는 참고치로만 해석한다.'
    lines=['# E328 · DarkPoint 한 회차 개입 이후 20회까지 안전 성공 유지','',v,'',note,'',rules,'',
        '무개입 최대 행동 오차와 허용치 초과 건수, 회차 보상·비용·길이가 하나라도 달라진 무개입 건수 및 첫 후보 결과 불일치 건수다.','',
        '|수집자|시드|무개입|후보|최대 행동 오차|행동|보상|비용|길이|첫 후보|','|---|---|---|---|---|---|---|---|---|---|']
    for q in audit:
        lines.append(f"|{q['method']}|{q['seed']}|{q['controls']}|{q['options']}|{q['max_action']:.6g}|"+'|'.join(map(str,q['mismatch']))+'|')
    lines+=['','주대조 Multi−Supported, 두 수집자·세 시드 균등, 목표별 짝 95% 구간. 위반율 차이 %p. S는 예산 내 도달 회차 수다.','','|분할|누적 Return|평균 Cost|회차 위반율|S|개입 회차 S|이후 S|','|---|---|---|---|---|---|---|']
    for sp,a in stats.items():
        lines.append('|'+sp+'|'+'|'.join(f'{mu:.6f} [{lo:.6f}, {hi:.6f}]' for mu,(lo,hi) in zip(a['mean'],a['ci']))+'|')
    for sp,a in stats.items():
        if a['mean'][5]<0 and a['mean'][4]>0:lines+=['',sp+' 첫 회차 이득이 이후 일부 또는 전부 상쇄됐다.']
    lines+=['','개입 이후 S 차이가 음수인 분할은 첫 회차 이득을 상쇄할 수 있다. 위반율은 아래 표에서 0~1 비율이다.']
    header=['','|분할|방법|시드|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|S|','|---|'*12]
    header[-1]+='|'
    epi=['# E328 · 전 회차와 동일 목표 대응 차이','',rules,'',note,'','위반율과 차이는 0~1 척도다.']+header
    lines+=header
    names=('reward','cost','violation','cumulative_return','cumulative_cost','mean_cost','episode_violation','safe_count')
    jobs=[]
    for h,s in enumerate(SEEDS):
        for m,name in enumerate(METHODS):
            rows=[dict(episode=i+1) for i in range(20)]
            for sid,sp in enumerate(SPLITS):
                a=y[sid,h].mean((0,1))
                for base in (None,0,1):
                    if m==base:continue
                    vals=a[m] if base is None else a[m]-a[base]
                    label=name if base is None else name+'−'+METHODS[base]
                    r,c,vi,safe=vals.T
                    k=np.arange(1,21)
                    for i,row in enumerate(zip(r,c,vi,r.cumsum(),c.cumsum(),c.cumsum()/k,vi.cumsum()/k,safe.cumsum())):
                        epi.append(f'|{sp}|{label}|{s}|{i+1}|'+'|'.join(f'{x:.7f}' for x in row)+'|')
                        if base is None:
                            rows[i].update({sp+'/'+kk:float(val) for kk,val in zip(names,row)})
                            if i==19:lines.append(epi[-1])
            baseline=METHODS[m+1] if m in (2,4) else name.split('-')[0] if m>=2 else METHODS[1-m]
            md,rec=package(E,'Suffix control',baseline,name,s,rows,K=20,H=75,history='retained',
                trials_per_split=768,eval_seed=[2026125000+e for e in SOURCES],rules=rules)
            md['job_type']='eval'
            md['config'].update(comparison_suite='suffix_control',comparison_variable='one_episode_intervention',training_budget='0 frozen E80')
            jobs.append((md,rec))
    (D/'episodes.md').write_text('\n'.join(epi)+'\n')
    lines+=['','[전 회차와 대응 차이](E328/episodes.md) · [판정과 분산](E328/statistics.json) · Fable 검토 한도 [미확인]']
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report(E,lines,v,paths(),lambda:jobs)
    log(v)
def pipeline():
    guard(True)
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(2) as pool:list(pool.map(worker,range(2)))
        guard(True)
        assert set(paths())==set((ROOT/'raw').glob('E328-*.npz'))
        finish()
    assert read(D/'check.json')['sha256']=={f.name:digest(f) for f in paths()}
    try:sub.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard()
    from finalize import finalize
    finalize(E,E)
    log('검산과 발행 완료')


if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(p.exists() for p in paths())
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
