"""E311: paired action-source by simulator-bank decomposition. Archived data only."""
from pathlib import Path
import fcntl,sys,os,json,traceback
import numpy as np
import bar_matched as src
from fixed_trial import REPO,P,ROOT,raw,out,digest,write,read,paused
from shape_publish import package,report

D=out(311)
PLAN=REPO/'research/protocols/20261222_push_cross.md'
SS=src.SEEDS
SP=src.SPLITS
METHODS=src.METHODS
MAIN='FMMode-DPT'
NAMES=('II','OI','IO','OO','total','action','environment','action_minus_environment','action_ID','action_OOD','environment_ID','environment_OOD')

def dst(s):
    return raw(311,s,'Cross','paired')

def meta():
    files=[Path(__file__),PLAN,P/'shape_publish.py',P/'bar_matched.py',P/'bar_matched_bank.py',
           P/'bar_bank.py',src.D/'check.json',src.D/'bank.json',src.D/'manifest.json']
    return dict(experiment_id='E311',comparison_suite='push_cross',comparison_variable='action_source_by_world',
        baseline='DPT',methods=['Cross'],references=list(METHODS),seeds=list(SS),eval_seed=[src.ES[t] for t in SP],
        attempt=1,training_budget='0 updates; archived E306 only',trials_per_split=256,retained_history=True,K=2,H=500,
        primary=MAIN+' action minus environment pp',threshold='paired CI excludes zero, sign checks per protocol',
        evaluation_protocol='retrospective cross of action source and bank',bootstrap_seed=2027160311,
        tags=['E311','icrl-comparison','push-cross'],trigger='3 archives, 54 diagonals and 512 physical tables',
        template='four paired cells, two change orders and seed deltas',expected=3,protocol=digest(PLAN),
        files={str(f.relative_to(REPO)):digest(f) for f in files})

def guard():
    if paused(311):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and digest(D/'registered.md')==digest(PLAN)
    assert read(D/'manifest.json')==meta()
    src.verify()

def tables():
    hashes=read(src.D/'bank.json')
    pairs=[]
    for sp in SP:
        rows=[]
        for i in range(256):
            path=src.path(sp,i)
            assert digest(path)==hashes[path.name]
            with np.load(path) as f:
                z,q=src.inputs(sp,i)
                assert f['seed']==src.ES[sp]+i and f['z']==z
                np.testing.assert_array_equal(f['q'],q)
                np.testing.assert_array_equal(f['grid'],src.GRID)
                np.testing.assert_array_equal(f['hit'],f['reward'].max(1)==10)
                assert not f['hit'][6]
                rows.append(f['hit'])
        pairs.append(np.array(rows))
    for i in range(256):
        z,q=src.inputs('ID',i)
        v,r=src.inputs('OOD',i)
        assert z==v and (q[1:]==r[1:]).all() and q[0]*r[0]>0
        assert abs(q[0])<=.075<=abs(r[0])<=.1
    return np.stack(pairs)

def compute(s,hits):
    ck=read(src.D/'check.json')['sha256']
    choices=np.empty((len(METHODS),2,256),int)
    for k,m in enumerate(METHODS):
        for j,sp in enumerate(SP):
            file=src.dst(s,m,sp)
            assert digest(file)==ck[file.name]
            with np.load(file) as f:
                a=f['choice'][:,1]
                assert ((0<=a)&(a<13)).all() and (f['choice'][:,0]==6).all()
                np.testing.assert_array_equal(hits[j,np.arange(256),a],f['success'].sum(1))
                choices[k,j]=a
    cells=np.stack([h[np.arange(256),choices[:,i]] for h in hits for i in range(2)],axis=-1)
    assert np.array_equal(choices[0,0],choices[0,1]) and METHODS[0]=='Truth'
    return dict(methods=np.array(METHODS),seed=s,choices=choices,cells=cells)

def decompose(rows):
    a,b,c,d=rows.transpose(2,0,1)
    act=(b-a+d-c)/2
    env=(c-a+d-b)/2
    return np.stack((a,b,c,d,d-a,act,env,act-env,b-a,d-c,c-a,d-b),axis=-1)

def verdict(t):
    avg,lo,hi,by=[np.array(t[k]) for k in ('mean','lo','hi','by')]
    if lo[4]>0:
        if lo[7]>0 and min(by[:,7])>0 and min(avg[8:10])>0:return '행동 변화 우선'
        if hi[7]<0 and max(by[:,7])<0 and min(avg[10:])>0:return '실행 조건 변화 우선'
    return '보류 · 행동과 실행 조건의 상대 기여 불확실'

def run():
    guard()
    hits=tables()
    rows=[]
    for s in SS:
        guard()
        data=compute(s,hits)
        path=dst(s)
        if not path.exists():write(path,**data)
        with np.load(path) as f:
            for k,v in data.items():np.testing.assert_array_equal(f[k],v)
            rows.append(f['cells'].astype(float).reshape(len(METHODS),128,2,4).mean(2)*100)
    bank=np.stack(rows,1)
    rng=np.random.default_rng(2027160311)
    ix=rng.integers(0,128,(10000,128))
    w=np.stack([np.bincount(row,minlength=128) for row in ix])/128
    stats={}
    for label,values in [(MAIN,bank[METHODS.index('FMMode')]-bank[METHODS.index('DPT')]),*zip(METHODS,bank)]:
        x=decompose(values)
        np.testing.assert_array_equal(x[:,:,4],x[:,:,5]+x[:,:,6])
        np.testing.assert_array_equal(x[:,:,7],x[:,:,1]-x[:,:,2])
        lo,hi=np.percentile(w@x.mean(0),[2.5,97.5],axis=0)
        stats[label]=dict(mean=x.mean((0,1)).tolist(),by=x.mean(1).tolist(),lo=lo.tolist(),hi=hi.tolist())
    assert stats['Truth']['mean'][5]==0
    orig=read(src.D/'statistics.json')
    for j,t in enumerate(SP):
        np.testing.assert_allclose(stats[MAIN]['mean'][3*j],orig[t+'/'+MAIN+'/success_pp']['mean'])
    decision=verdict(stats[MAIN])
    rules=PLAN.read_text().split('## 방법')[1].split('## 기준')[0].strip()
    body=['# E311 · Push Bar 위치 이동과 행동 선택의 교차 진단','',decision,'',rules,'',
          'E306 사후 탐색. 자료 시드가 아닌 128쌍을 대응 재표집한 95% 구간이며 학습 시드는 고정했다. [시드별 진단](E311/cells.md) · [원 주행 전 회차](E306/episodes.md).',
          '|FMMode−DPT|평균 %p|95% 구간|52 / 53 / 54|','|---|---|---|---|']
    t=stats[MAIN]
    for i,key in enumerate(NAMES):
        body.append(f"|{key}|{t['mean'][i]:+.3f}|[{t['lo'][i]:+.3f}, {t['hi'][i]:+.3f}]|"+' / '.join(f'{x[i]:+.3f}' for x in t['by'])+'|')
    body+=['','모든 정책 [혼합 · 휴리스틱 포함], Truth [정답 참조]. 변화량 단위 %p.',
           '|방법|전체 변화|행동 기여|실행 조건 기여|','|---|---|---|---|']
    seedlines=['# E311 · 시드별 분해','',rules,'','|방법|시드|'+'|'.join(NAMES)+'|','|---'*(len(NAMES)+2)+'|']
    jobs=[]
    for label,t in stats.items():
        if label!=MAIN:body.append('|'+label+'|'+''.join(f'{v:+.3f}|' for v in t['mean'][4:7]))
        for s,x in zip(SS,t['by']):
            seedlines.append(f'|{label}|{s}|'+''.join(f'{v:+.4f}|' for v in x))
    for i,s in enumerate(SS):
        row={('paired' if m==MAIN else m)+'/'+k+'_pp':v for m,t in stats.items() for k,v in zip(NAMES,t['by'][i])}
        md,rec=package('E311','Push cross','DPT','Cross',s,[row],K=2,H=500,history='E306 failure retained',rules=rules)
        md['config'].update(comparison_suite='push_cross',comparison_variable='action_source_by_world',eval_seed=[src.ES[t] for t in SP])
        jobs.append((md,rec))
    guard()
    files=[dst(s) for s in SS]
    if not (D/'check.json').exists():
        (D/'cells.md').write_text('\n'.join(seedlines)+'\n')
        write(D/'statistics.json',**stats)
        (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
        report('E311',body,decision,files,lambda:jobs)
    assert read(D/'check.json')['sha256']=={p.name:digest(p) for p in files}
    assert read(D/'statistics.json')==stats and read(D/'check.json')['verdict']==decision
    try:
        from length_finish import pending,publish
        publish([j for j in jobs if pending(j)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    guard()
    finalize('E311','E311')

if __name__=='__main__':
    if sys.argv[1]=='register':
        D.mkdir(exist_ok=True)
        assert not paused(311) and not any(D.iterdir()) and not any(dst(s).exists() for s in SS)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta())
        guard()
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
