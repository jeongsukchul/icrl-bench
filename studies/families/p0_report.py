"""P0 matched-map and matched-prefix checks with local W&B summaries."""
import sys,json
import numpy as np
from itertools import product
from p0_spec import *
from results import curves
from commit_report import metrics
from prior_report import verdict
from shape_publish import package,report

TITLE={145:'모순 확률',146:'갱신과 결정',147:'선택 교정'}
BASE={145:'EmptyFM',146:'UpdatedPoint',147:'RandomFM'}
VARIABLE={145:'prefix_mask',146:'decision',147:'repair'}

def entry(i,m,s,rows,paths):
    label=f'E{report_id(i)}'
    meta,_=package(label,'HiddenRoute '+TITLE[i],BASE[i],m,s,rows,environment='HiddenRoute',eval_seed=ES,
                   K=20,H=75,trials_per_split=256,retained_history=True,protocol_sha=digest(PLAN),
                   evaluation_protocol=PLAN.name,required_baselines=[] if i==145 else list(DIRECT),
                   source_files=[p.name for p in paths])
    meta['job_type']='diagnostic' if i==145 else 'eval'
    meta['config'].update(comparison_suite='Evidence-'+label,comparison_variable=VARIABLE[i],
                          training_budget='frozen, 0 updates',research_topic='failure-evidence')
    meta['tags']+=['failure-evidence','HiddenRoute']
    return meta,rows


def save(i,lines,decision,paths,jobs,ep,seeds):
    title=f'E{report_id(i)}'
    d=out(i)
    assert len(jobs)==len(METHODS[i])*len(SEEDS) and len(set(paths))==len(jobs)*(3 if i==145 else 2)
    assert all(len(row)==20 for _,row in jobs)
    if REPEAT:
        from p0_sensitivity import training, sensitivity
        jobs.extend(training(i,entry))
        lines=[x.replace('세 시드','여섯 시드').replace('42 / 43 / 44','45 / 46 / 47 / 48 / 49 / 50')
                .replace('E147 Original','E150 Original').replace('E146의','E149의') for x in lines]
        lines.extend(sensitivity(i))
    (d/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    for f,table in [('episodes',ep),('seeds',seeds)]:
        (d/(f+'.md')).write_text('\n'.join(table)+'\n')
    lines.insert(0,'# '+title+' · HiddenRoute '+TITLE[i])
    lines.insert(1,'')
    lines.insert(2,decision)
    detail='신규 학습 45~50' if REPEAT else '학습 42·43·44'
    lines.insert(3,f'{detail}, 평가 {ES}, ID·OOD 각각 공통 256지도, K20 H75, 회차 간 이력 유지. 평가 중 추가 훈련 없음. [전 회차]({title}/episodes.md) · [시드별]({title}/seeds.md)')
    report(title,lines,decision,paths,lambda:jobs)


def fmt(xs):
    return '|'.join(f'{v:.4f}' for v in xs)+'|'


def drive(i):
    values,scene,paths,jobs={},{},[],[]
    for s,m in product(SEEDS,METHODS[i]):
        rows=[{'episode':k+1} for k in range(20)]
        for sp in SPLITS:
            path=file(i,s,m,sp)
            paths.append(path)
            with np.load(path) as f:
                assert f['protocol']==digest(PLAN) and f['eval_seed']==ES
                assert f['method']==m and f['seed']==s and f['split']==sp
                for field in ('world','starts','budget'):
                    np.testing.assert_array_equal(scene.setdefault((sp,field),f[field]),f[field])
                r,c,l=f['reward'],f['cost'],f['length']
                assert r.shape==l.shape==c.shape==(256,20)
                assert np.isin(r,[0,1]).all() and np.isin(c,[0,1]).all() and (r+c<=1).all()
                np.testing.assert_array_equal(f['success'],r)
                assert ((l>=1)&(l<=75)).all() and not f['budget'].any()
                d=metrics(f)
                d['missed']=(d['post_opportunities']&(r==0)).astype(float)
                d['gate_repairs']=d['goal_repairs']=np.zeros_like(c)
                if m not in DIRECT:
                    assert f['actor_sha']==digest(modeldir(93,s)/'Adapt.msgpack')
                    for k in ('reward','cost'):np.testing.assert_array_equal(f['step_'+k].sum(2),f[k])
                    if i==146 and m!='Uniform':
                        with np.load(file(146,s,'HitLock',sp)) as b:
                            pre=b['reward'].cumsum(1)==b['reward']
                            for k in ('executed','reward','cost','length','xy'):
                                np.testing.assert_array_equal(b[k][pre],f[k][pre])
                        if m=='FrozenPoint':
                            fixed=f['executed'][:,:,3]
                            assert (np.abs(np.diff(fixed,axis=1))[~pre[:,:-1]]<2.e-5).all()
                    if i==147 and m not in REFS:
                        h=next(h for h in HEADS if m.endswith(h))
                        mode=m[:-len(h)]
                        assert digest(modeldir(137,s)/('Fit'+h+'.msgpack'))==f['est_sha']
                        bad,moves,code,prop=f['bad'],f['moves'],f['executed'],f['proposal']
                        same=np.stack([prop[:,:,:3].argmax(2)==code[:,:,:3].argmax(2),prop[:,:,3]==code[:,:,3]],2)
                        assert same[~moves].all() and not moves[d['post_opportunities']].any()
                        if mode=='Random':
                            for x in (moves,bad):assert x.shape==(256,20,2)
                            np.testing.assert_array_equal(moves.reshape(16,16,20,2).sum(1),bad.reshape(16,16,20,2).sum(1))
                        elif mode=='Range':
                            np.testing.assert_array_equal(moves[:,:,1],(np.abs(prop[:,:,3])>.75)&~d['post_opportunities'])
                        else:
                            np.testing.assert_array_equal(moves,bad&np.array([mode in ('Both','Gate'),mode in ('Both','Goal')]))
                        d['gate_repairs'],d['goal_repairs']=moves[:,:,0],moves[:,:,1]
                values[sp,m,s]=d
                for key,col in curves(d).items():
                    for t,row in enumerate(rows):row[sp+'/'+key]=float(col[t])
                for t,row in enumerate(rows):row[sp+'/episode']=t+1
        jobs.append(entry(i,m,s,rows,paths[-2:]))
    def summary(d):
        return fmt([d['return'].sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),
                    d['discovered'][...,4].mean(),d['discovered'][...,-1].mean(),d['missed'].sum(-1).mean(),
                    d['gate_repairs'].sum(-1).mean(),d['goal_repairs'].sum(-1).mean()])
    head='누적 Return|평균 Cost|회차 위반 %|5회 내 발견 %|20회 내 발견 %|발견 후 실패 수|통로 교체 수|y 교체 수|'
    lines=['|분할|방법|'+head,'|'+'---|'*10]
    seeds=['|분할|방법|시드|'+head,'|'+'---|'*11]
    ep=['|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|누적 회차 성공 %|한 번 이상 성공 %|','|'+'---|'*13]
    rv={}
    for sp,m in product(SPLITS,METHODS[i]):
        d={k:np.stack([values[sp,m,s][k] for s in SEEDS]) for k in values[sp,m,SEEDS[0]]}
        lines.append(f'|{sp}|{m}|'+summary(d))
        for s in SEEDS:seeds.append(f'|{sp}|{m}|{s}|'+summary(values[sp,m,s]))
        cv=curves({key:v.mean(0) for key,v in d.items()})
        for t in range(20):
            cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost',
                  'cumulative_violation','success','mean_success','discovered')
            ep.append(f'|{sp}|{m}|{t+1}|'+fmt(cv[a][t] for a in cols))
        rv[sp,m]=np.stack([d['return'].sum(2),d['cost'].mean(2),d['violation'].mean(2)])
    groups=256 if i==146 else 16
    mix=np.random.default_rng(ES).multinomial(groups,np.ones(groups)/groups,size=4000)/groups
    contrasts=['|분할|비교|Δ 누적 Return|지도 95%|42 / 43 / 44|Δ 평균 Cost|Δ 위반 %p|','|'+'---|'*7]
    tests={}
    for sp in SPLITS:
        def contrast(label,z):
            r,c,v=z
            ds=r.mean(1)
            lo,hi=np.quantile(mix@r.mean(0).reshape(groups,-1).mean(1),[.025,.975])
            runs=' / '.join(f'{u:+.4f}' for u in ds)
            contrasts.append(f'|{sp}|{label}|{r.mean():+.4f}|{lo:+.4f} ~ {hi:+.4f}|{runs}|{c.mean():+.4f}|{v.mean():+.4f}|')
            tests[sp,label]=(r.mean(),lo,hi,ds,c.mean(),v.mean())
        def diff(a,b):return rv[sp,a]-rv[sp,b]
        if i==146:
            for a,b in [('UpdatedSample','UpdatedPoint'),('FrozenSample','FrozenPoint'),
                        ('UpdatedSample','FrozenSample'),('UpdatedPoint','FrozenPoint'),
                        ('UpdatedPoint','HitLock'),('UpdatedSample','HitLock'),('HitLock','Uniform')]:
                contrast(a+' − '+b,diff(a,b))
            contrast('표본 효과 갱신 − 동결',diff('UpdatedSample','UpdatedPoint')-diff('FrozenSample','FrozenPoint'))
        else:
            for ref in ('Random','Original','Range','Gate','Goal'):
                contrast('평균 Both − '+ref,np.mean([diff('Both'+h,ref+h) for h in HEADS],0))
            for h in HEADS:
                for ref in ('Random','Original','Range','Gate','Goal'):
                    contrast(h+' Both − '+ref,diff('Both'+h,ref+h))
    labels=['UpdatedSample − UpdatedPoint'] if i==146 else ['평균 Both − Random','평균 Both − Original']
    decisions=[]
    for label in labels:
        safe=all(tests[sp,label][4]<=.01 and tests[sp,label][5]<=1 for sp in SPLITS)
        v=verdict(tests['OOD',label],safe).replace('P1 검토 후보','통과')
        decisions.append(label+' '+v)
        if v!='통과':break
    intro=['주 기준은 OOD 누적 Return +0.5 이상과 구간 하한 양수, 세 시드 모두 양수, ID·OOD 각각 Cost 증가 ≤0.01 및 위반율 증가 ≤1%p. 매회 예산 0 복원.',
           f'모델 고정, {groups}개 단위로 같은 지도 짝지어 4000회 재표집. 학습 시드 불확실성 미포함. DPTFull·ASTEROIDFull은 수기 규칙과 제어기를 공유하지 않는다.']
    if i==146:
        intro+=['Uniform은 독립 균등과 성공 기억이다. 나머지 개입군은 첫 성공까지 정확한 사후표본으로 동일 경로를 검산했다. HitLock은 도달 위치를 고정한다.',
                'Frozen은 첫 성공까지의 분포, Updated는 이후에도 갱신한 분포다. Point는 평균에 가장 가까운 유효점, Sample은 매회 독립 추출이다.']
    else:
        intro+=['Original은 Write, Gate·Goal·Both는 모순 축만 교체, Range는 원 범위를 벗어난 y만 교체한다. 첫 성공 뒤에는 도달 y를 고정한다. HitLock과 UpdatedSample은 E146의 전체 사후표본 참조다.',
                'Random은 각 회차 고정 16지도 내 자체 모순 개수만큼 미확정 축을 무작위 교체했다. 총 교체 수는 경로에 따라 달라진다. 표는 지도당 평균 교체 시도다. 블록 간 16개 단위로 재표집했다.']
    intro+=['W&B는 ID 또는 OOD/episode 대비 cumulative_return, mean_cost, cumulative_violation, discovered를 본다.','']
    save(i,intro+contrasts+['']+lines,' · '.join(decisions),paths,jobs,ep,seeds)


if __name__=='__main__':
    i=int(sys.argv[1])
    guard(i)
    if i==145:
        from p0_counts import probe_report
        probe_report(entry,save)
    else:drive(i)
