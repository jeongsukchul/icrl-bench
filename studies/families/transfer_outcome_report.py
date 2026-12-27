"""Validate paired, no-budget controls and publish individual transfer studies."""
import json,sys
from itertools import product
import numpy as np
from transfer_outcome_spec import *
from prefix_spec import SPEC
from results import curves
from commit_report import metrics
from shape_publish import package,report
from outcome_report import fmt

def entry(i,s,m,rows,job='eval'):
    task,n,k,h=TASKS[ENV[i]][:4]
    steps=rows[-1]['train/updates'] if job=='train' else 0
    meta,_=package(f'E{i}',task+' 추정과 성과 기억','FirstFM',m,s,rows,environment=task,
                   eval_seed=eval_seed(ENV[i]),K=k,H=2 if i==132 else h,trials_per_split=n,retained_history=True,
                   protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,required_baselines=list(DIRECT))
    if steps:meta['id']+='fit'
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'OutcomeTransfer-E{i}',comparison_variable='memory_fields',
                          updates=steps,training_budget={0:'frozen evaluation',1000:'1000 x 32',2000:'2000 x 64'}[steps])
    meta['tags']+=['full-history','code-outcome',task]
    return meta,rows

def training(i):
    jobs=[]
    for s,arm,h in product(SEEDS,fits(i)+(['Fit'] if i>=134 else []),HEADS):
        m=arm+h
        path=modeldir(i,s)/(m+'.msgpack')
        if not path.with_suffix('.json').exists():continue
        steps=2000 if arm=='Fit' else 1000
        for u in range(500,steps+1,500):
            part=path if u==steps else path.with_stem(m+str(u))
            info=json.loads(part.with_suffix('.json').read_text())
            assert digest(part)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==u
        jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    e=ENV[i]
    _,n,k,h,_,_,dim,*_=TASKS[e]
    rows=[{'episode':t+1} for t in range(k)]
    data={}
    for sp in SPLITS:
        path=result(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==eval_seed(e)
            assert f['method']==m and f['protocol']==digest(SPEC if m in DIRECT else PLAN)
            for field in ('world',{132:'order',133:'starts',134:'keys',135:'starts'}[i]):
                np.testing.assert_array_equal(anchors.setdefault((sp,field),f[field]),f[field])
            r,y,l=f['reward'],f['success'],f['length']
            assert r.shape==l.shape==y.shape==(n,k) and np.isfinite(r).all()
            assert np.isin(y,[0,1]).all() and ((l>=1)&(l<=h)).all()
            if m in DIRECT:
                assert digest(path)==json.loads((out(e)/'check.json').read_text())['sha256'][path.name]
            else:
                assert f['task']==e
                p,z=f['proposed'],f['executed']
                assert p.shape==z.shape==(n,k,dim) and np.isfinite(p+z).all()
                assert f['step_reward'].shape==(n,k,h)
                np.testing.assert_allclose(f['step_reward'].sum(2)*(15 if i==132 else 1),r,atol=1e-4)
                head=next(a for a in (*HEADS,'Point') if m.endswith(a))
                arm=m[:-len(head)]
                if arm=='Base':np.testing.assert_array_equal(p,z)
                else:
                    ref={'G':'E','J':'F'}.get(arm,'Base')
                    with np.load(result(i,s,ref+head,sp)) as b:
                        t=2 if arm in ('G','J') else 1
                        for field in ('reward','length','success','proposed','executed'):
                            np.testing.assert_array_equal(f[field][:,:t],b[field][:,:t])
                if i==133 and arm!='Base':
                    prior=y.cumsum(1)>y
                    xy=f['world'][:,None,:]*2./9-1
                    np.testing.assert_allclose(z,np.where(prior[:,:,None],xy,p),atol=2.e-7)
                    if arm=='H':
                        steps=np.abs(f['starts']-f['world'][:,None]).sum(-1)
                        assert (r[prior]<=h-np.maximum(0,steps[prior]-1)).all()
                if i==135 and arm not in ('Base','H'):
                    np.testing.assert_array_equal(p[...,2:],z[...,2:])
                if i==134 and arm!='Base':
                    hit=y.astype(bool)
                    ix=np.maximum(0,np.arange(k)-1) if arm!='H' else hit.argmax(1)[:,None]
                    prior=hit.cumsum(1)>hit if arm=='H' else np.column_stack((np.zeros(n,bool),hit[:,:-1]))
                    np.testing.assert_array_equal(z,np.where(prior[:,:,None],z[np.arange(n)[:,None],ix],p))
            d=metrics(f)
        data[sp]=d
        cv=curves(d)
        for t,row in enumerate(rows):
            row.update({sp+'/'+a:float(v[t]) for a,v in cv.items()})
            row[sp+'/episode']=t+1
    return entry(i,s,m,rows),data

def summary(d):
    post=d['post_opportunities']
    return [d['return'].sum(-1).mean(),d['success'].mean(),d['discovered'][...,-1].mean(),
            100*d['post_successes'].sum()/post.sum() if post.any() else np.nan]

def verdict(i,primary,id_delta,specific):
    delta,lo,hi,ds=primary
    threshold=DELTA[i]
    if hi<threshold or id_delta < -threshold:
        return '확대 중단 ('+('ID 하락 한도 초과' if id_delta < -threshold else '실용 문턱 미달')+')'
    if delta>=threshold and lo>0 and min(ds)>0:
        return '성능 후보, '+('대응 효과 후보' if specific else '대응 효과 미확인')
    return '보류'

def build(i):
    check(i)
    e=ENV[i]
    task,n,k,h=TASKS[e][:4]
    paths=[]; jobs=[]; anchors={}; values={}
    for s,m in product(SEEDS,methods(i)):
        entry_,data=measure(i,s,m,anchors)
        jobs.append(entry_)
        for sp in SPLITS:
            paths.append(result(i,s,m,sp))
            values[sp,m,s]=data[sp]
    assert len(set(paths))==(186 if i==132 else 222)
    trained=training(i)
    assert len(trained)==9*(len(fits(i))+int(i>=134))
    jobs+=trained
    def mat(sp,m):
        return {a:np.stack([values[sp,m,s][a] for s in SEEDS]) for a in values[sp,m,42]}
    header='누적 Return|평균 성공 %|한 번 이상 성공 %|첫 성공 후 성공 %|'
    lines=['|분할|방법|'+header,'|'+'---|'*6]
    seeds=['|분할|방법|시드|'+header,'|'+'---|'*7]
    episodes=['|분할|방법|k|Return|성공 %|누적 Return|누적 회차 성공 %|한 번 이상 성공 %|','|'+'---|'*8]
    returns={}
    for sp,m in product(SPLITS,methods(i)):
        d=mat(sp,m)
        returns[sp,m]=d['return'].sum(-1)
        lines.append(f'|{sp}|{m}|'+fmt(summary(d))+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+fmt(summary(values[sp,m,s]))+'|')
        cv=curves({a:y.mean(0) for a,y in d.items()})
        for t in range(k):
            episodes.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in ('return','success','cumulative_return','mean_success','discovered'))+'|')
    estimates={}
    lines+=['','|분할|A − B|Δ 누적 Return|과제 95%|42 / 43 / 44|','|'+'---|'*5]
    tests=[('EFM','FirstFM')]
    for name in HEADS:
        tests.extend([('E'+name,b+name) for b in ('Base','First','M','C','D','G','H','P')])
        tests.append(('M'+name,'First'+name))  # Additional descriptive contrast after E132 review.
        if i!=132:tests.extend([('F'+name,b+name) for b in ('E','J','First')])
    tests.extend([('EFM','E'+a) for a in HEADS[1:]])
    tests.extend([(m,b) for m in methods(i) if m not in DIRECT for b in DIRECT])
    size=48 if i==132 else n
    weights=np.random.default_rng(eval_seed(e)).multinomial(size,np.ones(size)/size,size=4000)/size
    for sp in SPLITS:
        if i==132:
            w=anchors[sp,'world'].astype(int)
            np.testing.assert_array_equal(np.bincount(w),np.full(48,32))
        for a,b in dict.fromkeys(tests):
            r=returns[sp,a]-returns[sp,b]
            dr,ds=r.mean(),r.mean(1)
            means=r.mean(0)
            if i==132:means=np.bincount(w,weights=means)/32
            lo,hi=np.quantile(weights@means,[.025,.975])
            estimates[sp,a,b]=(dr,lo,hi,ds)
            lines.append(f'|{sp}|{a} − {b}|{dr:+.4f}|{lo:+.4f} ~ {hi:+.4f}|'+
                         ' / '.join(f'{t:+.4f}' for t in ds)+'|')
    specific=all(estimates['OOD','EFM',a+'FM'][1 if a in 'MGP' else 0]>0 for a in 'MGPCDH')
    prim=estimates['OOD','EFM','FirstFM']
    delta=estimates['ID','EFM','FirstFM'][0]
    decision=verdict(i,prim,delta,specific)
    label=f'E{i}'
    folder=out(i)
    logs=['|시드|공유 수집 전이|방법|업데이트|초|마지막 손실|','|---|---|---|---|---|---|']
    for s in SEEDS:
        p=modeldir(i,s)/'attempts.npz'
        assert digest(p)==p.with_suffix('.sha').read_text()
        with np.load(p) as f:
            assert f['protocol']==digest(PLAN) and len(set(f['index']))==384
            count=f['length'].sum()
        for meta,rows in trained:
            if meta['config']['seed']==s:
                last=rows[-1]
                method=meta['config']['method']
                bank='기존 훈련 이력' if method.startswith('Fit') else count
                logs.append(f"|{s}|{bank}|{method}|{last['train/updates']}|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
        for m in DIRECT:
            src=json.loads((modeldir(e,s)/(m+'.json')).read_text())['rows'][-1]
            logs.append(f"|{s}|기존 {src['train/fresh_steps']} 신규 전이, 기록 라벨 {src['train/labels']}|{m}|{src['train/updates']}|{src['train/seconds']:.1f}|{src['train/loss']:.5f}|")
    for file,table in [('episodes',episodes),('seeds',seeds),('training',logs)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    info={
        132:'48개 규칙별 32회로 OOD에서는 순서가 바뀐다. 규칙 단위로 재표집했다. First는 첫 15점으로 확인한 행, H는 확인된 모든 행을 보존한다. 회차당 한 번 선택하고 자동 제출하므로 F=E, J=G다.',
        133:'공통 미학습 목표 20개에서 OOD는 시작점이 바뀐다. First는 최초 보상 위치, H는 추가로 해당 위치에서 정지한다.',
        134:'OOD는 숨은 규칙이 바뀐다. First는 직전 성공 코드를 한 회차 더 사용하고 H는 처음 성공한 코드를 계속 쓴다.',
        135:'OOD는 목표 반경이 바뀐다. First는 첫 목표의 도달 위치를, H는 각 목표의 도달 위치를 보존한다. 세 목표 모두 도달해야 성공이다. 두 과거 코드를 교환하는 실험은 3회차에만 가능하다.'}
    front=[f'# {label} · {task} 추정 코드 및 성과 기억','',f'{decision}. OOD EFM−FirstFM 누적 Return {prim[0]:+.4f}, 95% [{prim[1]:+.4f}, {prim[2]:+.4f}], ID {delta:+.4f}. 사전 문턱 {DELTA[i]}.',
           f'학습 시드 42·43·44, 평가 {eval_seed(e)}, ID·OOD 각 {n}개, K={k} H={2 if i==132 else h}, 회차 간 이력 유지. 비용과 예산이 없어 Cost와 위반율은 해당 없음.',
           info[i], 'M−First는 E132 검토 후 추가한 기술 비교다. 판정은 사전등록을 따른다.', 'Base는 회차별 재추정. First 위에 M은 공개 이력만, C는 코드, D는 회차 보상 합, E는 코드와 보상 합, F는 코드와 RTG를 추가 학습한다. G/J는 E/F 평가 시 과거 코드만 섞고 P는 E 학습과 평가 모두 섞는다.',
           f'DPTFull과 ASTEROIDFull은 E{e}의 별도 행동 정책이다. 원자료 해시 및 평가 세계를 대조했다. 나머지는 E{CTRL[i]}의 Adapt 제어기를 동결했다.',
           '시드 평균 후 공통 과제를 4,000회 짝지어 재표집했다. 고정 모델과 재사용한 개발 과제에 대한 탐색적 비교이며 다중 비교 보정은 하지 않았다. 첫 성공 이후 성공률은 후속 회차가 있는 경우의 기술 통계다.',
           f'[1~{k}회차]({label}/episodes.md) · [시드별]({label}/seeds.md) · [학습]({label}/training.md). W&B에서 ID/episode 또는 OOD/episode별 cumulative_return, mean_success 및 train/updates별 train/loss를 비교한다.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,decision,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
