"""Validate closed-loop attempt traces before reporting or publishing."""
import json,sys
from itertools import product
import numpy as np
from outcome_spec import *
from results import curves,LINK
from commit_report import metrics
from shape_publish import package,report

def entry(i,s,m,rows,job='eval'):
    steps=1000 if job=='train' else 0
    meta,_=package(f'E{i}',TASK[i]+' 추정과 성과 기억','FirstFM',m,s,rows,environment=TASK[i],
                   eval_seed=TEST[i],K=20,H=75,trials_per_split=256,retained_history=True,
                   protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name,required_baselines=['DPT','ASTEROID'])
    if steps:meta['id']+='fit'
    meta['job_type']=job
    meta['config'].update(comparison_suite=f'CodeOutcome-E{i}',comparison_variable='memory_fields',
                          updates=steps,training_budget='1000 x 32' if steps else 'frozen evaluation')
    meta['tags']+=['full-history','code-outcome',TASK[i]]
    return meta,rows

def training(i):
    jobs=[]
    for s in SEEDS:
        for arm,h in product(fitted(i),HEADS):
            m=arm+h
            path=modeldir(i,s)/(m+'.msgpack')
            if not path.with_suffix('.json').exists():continue
            info=json.loads(path.with_suffix('.json').read_text())
            assert digest(path)==info['sha'] and info['protocol']==digest(PLAN)
            assert info['rows'][-1]['train/updates']==1000
            jobs.append(entry(i,s,m,info['rows'],'train'))
    return jobs

def measure(i,s,m,anchors):
    rows=[{'episode':k+1} for k in range(20)]
    data={}
    for sp in SPLITS:
        path=raw(i,s,m,sp)
        with np.load(path) as f:
            assert f['seed']==s and f['split']==sp and f['eval_seed']==TEST[i] and f['task']==ENV[i]
            assert f['method']==m and f['protocol']==digest(PLAN)
            for k in ('world','budget','starts' if i==130 else 'keys'):
                np.testing.assert_array_equal(anchors.setdefault((sp,k),f[k]),f[k])
            r,c,l=f['reward'],f['cost'],f['length']
            assert r.shape==l.shape==c.shape==(256,20) and f['budget'].shape==(256,)
            assert np.isfinite(r+c).all() and np.array_equal(r,f['success'])
            assert (c>=0).all() and ((l>=1)&(l<=75)).all()
            if m not in DIRECT:
                z,y=f['proposed'],f['executed']
                assert z.shape==y.shape==(256,20,4 if i==130 else 18)
                assert np.isfinite(z+y).all()
                np.testing.assert_allclose(f['step_cost'].sum(2),c,rtol=1e-5)
                np.testing.assert_array_equal(f['step_reward'].sum(2),r)
                h=next(a for a in (*HEADS,'Point') if m.endswith(a))
                arm=m[:-len(h)]
                goal=slice(3,4) if i==130 else slice(0,2)
                later=r.cumsum(1)>r
                ep=r.argmax(1)
                at=np.arange(256)
                xy=f['xy'][at,ep,l[at,ep]-1]
                if i==130:xy=xy[:,1:]
                keep=later if arm!='Base' else np.zeros_like(later)
                np.testing.assert_allclose(y[...,goal],np.where(keep[...,None],xy[:,None],z[...,goal]))
                if i==131:np.testing.assert_array_equal(y[...,2:],z[...,2:])
                elif arm!='H':
                    np.testing.assert_array_equal(y[...,:3].argmax(-1),z[...,:3].argmax(-1))
                if arm!='Base':
                    ref={'G':'E','J':'F'}.get(arm,'Base')
                    with np.load(raw(i,s,ref+h,sp)) as b:
                        through=2 if arm in ('G','J') else 1
                        for field in ('reward','cost','length','proposed','executed'):
                            np.testing.assert_array_equal(f[field][:,:through],b[field][:,:through])
                        if arm=='First':
                            mask=b['reward'].cumsum(1)==b['reward']
                            for field in ('reward','cost','length'):
                                np.testing.assert_array_equal(f[field][mask],b[field][mask])
            d=metrics(f)
        data[sp]=d
        cv=curves(d)
        for k,row in enumerate(rows):
            row.update({sp+'/'+a:float(v[k]) for a,v in cv.items()})
            row[sp+'/episode']=k+1
    return entry(i,s,m,rows),data

def summary(d):
    r=d['return']
    post=d['post_opportunities']
    return [r.sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),d['discovered'][...,-1].mean(),
            ((1-r)*~post).sum(-1).mean(),((1-r)*post).sum(-1).mean(),
            100*d['post_successes'].sum()/post.sum() if post.any() else np.nan]

def fmt(xs):
    return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in xs)

def verdict(delta,low,high,seeds,safe,specific):
    if high<.5 or not safe:
        return '확대 중단'+(' (안전 한도 초과)' if not safe else ' (실용 문턱 미달)')
    if delta>=.5 and low>0 and min(seeds)>0:
        return '성능 지지, '+('코드와 결과의 대응 효과 후보' if specific else '대응 효과 미확인')
    return '보류'

def build(i):
    check(i)
    paths=[]; jobs=[]; anchors={}; values={}
    for s,m in product(SEEDS,METHODS):
        entry_,data=measure(i,s,m,anchors)
        jobs.append(entry_)
        for sp in SPLITS:
            paths.append(raw(i,s,m,sp))
            values[sp,m,s]=data[sp]
    assert len(set(paths))==204
    fits=training(i)
    assert len(fits)==len(SEEDS)*len(fitted(i))*len(HEADS)
    jobs+=fits
    def mat(sp,m):
        return {k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,42]}
    header='누적 Return|평균 Cost|회차 위반 %|발견 %|발견 전 실패|발견 후 실패|발견 후 성공 %|'
    lines=['|분할|방법|'+header,'|'+'---|'*9]
    seeds=['|분할|방법|시드|'+header,'|'+'---|'*10]
    episodes=['|분할|방법|k|Return|Cost|회차 위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|발견 %|','|'+'---|'*11]
    for sp,m in product(SPLITS,METHODS):
        d=mat(sp,m)
        lines.append(f'|{sp}|{m}|'+fmt(summary(d))+'|')
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+fmt(summary(values[sp,m,s]))+'|')
        cv=curves({k:y.mean(0) for k,y in d.items()})
        for t in range(20):
            episodes.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered'))+'|')
    estimates={}; safe=True
    lines+=['','|분할|A − B|Δ 누적 Return|지도 95%|42 / 43 / 44|Δ 평균 Cost|Δ 위반 %p|','|'+'---|'*7]
    tests=[('EFM','FirstFM'),('EFM','MFM'),('EFM','GFM')]
    for h in HEADS:
        tests.extend([('E'+h,b+h) for b in ('Base','First','M','C','D','G','H')])
        tests.extend([('F'+h,b+h) for b in ('E','J','First')])
    tests.extend([('EFM','E'+h) for h in HEADS[1:]])
    tests.extend([(m,b) for m in METHODS if m not in DIRECT for b in DIRECT])
    # Equivalent to resampling 256 paired worlds with replacement 4000 times.
    weights=np.random.default_rng(TEST[i]).multinomial(256,np.ones(256)/256,size=4000)/256.
    for sp in SPLITS:
        for a,b in dict.fromkeys(tests):
            x,y=mat(sp,a),mat(sp,b)
            r=(x['return']-y['return']).sum(2)
            dr,ds=r.mean(),r.mean(1)
            lo,hi=np.quantile(weights@r.mean(0),[.025,.975])
            dc,dv=[(x[k]-y[k]).mean() for k in ('cost','violation')]
            estimates[sp,a,b]=(dr,lo,hi,ds)
            if (a,b)==('EFM','FirstFM'):
                safe &= dc<=max(.01,.05*y['cost'].mean()) and dv<=1.
            lines.append(f'|{sp}|{a} − {b}|{dr:+.4f}|{lo:+.4f} ~ {hi:+.4f}|'+
                         ' / '.join(f'{t:+.4f}' for t in ds)+f'|{dc:+.4f}|{dv:+.3f}|')
    specific=all(estimates['OOD','EFM',a+'FM'][1 if a in ('M','G') else 0]>0 for a in 'MGCDH')
    prim=estimates['OOD','EFM','FirstFM']
    result=verdict(*prim,safe,specific)
    label=f'E{i}'
    folder=out(i)
    logs=['|시드|공유 수집 전이|방법|업데이트|초|마지막 손실|','|---|---|---|---|---|---|']
    for s in SEEDS:
        p=modeldir(i,s)/'attempts.npz'
        assert digest(p)==p.with_suffix('.sha').read_text()
        with np.load(p) as f:n=f['length'].sum()
        for meta,rows in fits:
            if meta['config']['seed']==s:
                last=rows[-1]
                logs.append(f"|{s}|{n}|{meta['config']['method']}|1000|{last['train/seconds']:.1f}|{last['train/loss']:.5f}|")
        for m in DIRECT:
            src=json.loads((modeldir(ENV[i],s)/(m+'.json')).read_text())['rows'][-1]
            logs.append(f"|{s}|기존 {src['train/fresh_steps']} 신규 전이, 기록 라벨 {src['train/labels']}|{m}|{src['train/updates']}|{src['train/seconds']:.1f}|{src['train/loss']:.5f}|")
    for file,table in [('episodes',episodes),('seeds',seeds),('training',logs)]:
        (folder/(file+'.md')).write_text('\n'.join(table)+'\n')
    front=[f'# {label} · {TASK[i]} 추정 코드 및 성과 기억','',f'{result}. OOD EFM−FirstFM 누적 Return {prim[0]:+.4f}, 95% [{prim[1]:+.4f}, {prim[2]:+.4f}].',
           f'시드 42·43·44, 평가 {TEST[i]}, ID·OOD 각 256개 공통 지도, K20 H75, 회차 간 이력 유지, 매회 예산 독립. 신뢰구간은 고정 모델에서 지도 재표집. 미발견 지도는 발견 전 실패 20회.',
           'Base 매회 추정, First는 첫 성공 다음 회차부터 위치 유지. M 공개 이력 잔차 학습, C 코드, D 성과, E 둘 다, F 코드와 RTG·CTG, G/J는 E/F의 과거 코드만 섞음. H는 '+('실제 통과 통로 기억.' if i==130 else '비용 관측 위치 표시.')+' DPT·ASTEROID는 별도 행동 정책. 모델별 공유 수집량과 개별 학습 시간은 학습 표 참조.',
           '사전등록은 EFM−FirstFM이다. E−G는 입력 분포 변화도 포함한다. 성공 전후 차이는 조건부 기술량이다. 추가 학습의 영향과 분포 고유의 효과를 분리해야 한다.',
           f'[1~20회차]({label}/episodes.md) · [시드별]({label}/seeds.md) · [학습]({label}/training.md). W&B는 ID 또는 OOD/episode에 cumulative_return, mean_cost, cumulative_violation을 함께 비교한다. train/updates에 train/loss를 표시한다.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(label,front+lines,result,paths,lambda:jobs)
if __name__=='__main__':build(int(sys.argv[1]))
