"""Paired-world audit, registered decision and local reports."""
from dynamics_study import *
from fixed_report import tri,metrics,curves,package,report,publish,pending
import json,traceback
def paired(x):
    per=x.sum(-1).mean(-1)
    d=x.sum(-1).mean(0)
    rng=np.random.default_rng(252)
    interval=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[1.25,98.75])
    return dict(mean=float(d.mean()),seeds=per.tolist(),bounds=interval.tolist())
def run(i,public=True):
    c=validate(i);d=out(i);e=f'E{i}';ss=c['seeds'];k=c['K'];old,src=FROM[i]
    title=c['comparison_suite']
    expert=('[훈련 전용 정답 참조] 과제 감독과 분할 전 PPO Teacher의 목표·규칙 코드. 기존 Teacher 노출 가능성.' if i==252 else
            '[훈련 전용 정답 참조] 69차원 규칙 감독. [휴리스틱] 학습 시 규칙·재고 계획 전문가. [휴리스틱] 추론 시 공개 재고 기반 유효 슬롯 마스크. [휴리스틱] 회차 성공은 +15 제출.')
    expert+=' [휴리스틱] ASTEROID 초기는 전문가 시연. [휴리스틱] 전이모델 훈련 자료는 균일 행동으로 수집했다.'
    def label(m):
        return m+(' [혼합 · 휴리스틱 포함]' if i==253 or m in NEW else '')
    data={};paths=[];entries=[];models={};init={}
    def entry(method,s,rows,job):
        meta,_=package(e,title,'First',method,s,rows,environment=title.split()[0],eval_seed=c['eval_seed'],
                 K=k,H=c['H'],trials_per_split=128,heuristic=RULE,expert=expert,retained_history=True,
                 evaluation_protocol=PLAN.name,protocol_sha=c['protocol'],source_experiment='E'+str(src))
        meta['job_type']=job;meta['tags']+=c['tags']
        meta['config'].update(comparison_suite=title,comparison_variable=c['comparison_variable'],training_budget=c['training_budget'] if method.startswith(('Dynamics','Shuffle')) else 'frozen',updates=3000 if job=='train' else 0)
        entries.append((meta,rows))
    for m,s in itertools.product(c['methods'],ss):
        rows=[dict(episode=t+1) for t in range(k)]
        for sp in SPLITS:
            f=raw(i,s,m,sp);paths.append(f)
            with np.load(f) as ar:x=dict(ar)
            assert (x['seed'],x['method'],x['split'],x['protocol'],x['eval_seed'])==(s,m,sp,c['protocol'],c['eval_seed'])
            with np.load(out(old)/(sp+'.npz')) as b:np.testing.assert_array_equal(x['world'],b['world'])
            for a in ('reward','success','length'):assert x[a].shape==(128,k) and np.isfinite(x[a]).all()
            assert np.isin(x['success'],[0,1]).all() and ((x['length']>0)&(x['length']<=c['H'])).all()
            if i==252:np.testing.assert_array_equal(x['success'],x['reward']>0)
            else:assert (x['length']==20).all()
            if m in REF:
                ref=path(old,m,s,s,sp)
                assert digest(ref)==x['source']==read(out(old)/'check.json')['sha256'][ref.name]
                with np.load(ref) as b:
                    for a in ('reward','success','length','world'):np.testing.assert_array_equal(x[a],b[a])
            else:
                assert f.with_suffix('.sha').read_text()==digest(f)
                np.testing.assert_array_equal(x['initial'],init.setdefault((s,sp),x['initial']))
            v=data[m,s,sp]=metrics(x)
            for j,row in enumerate(rows):row[sp+'/episode']=j+1
            for key,vals in curves(v).items():
                for row,val in zip(rows,vals):row[sp+'/'+key]=float(val)
        entry(m,s,rows,'eval')
    assert len(set(paths))==c['expected']
    for m,s in itertools.product(NEW[1:],ss):
        f=modeldir(i,s)/(m+'.msgpack');meta=read(f.with_suffix('.json'))
        assert digest(f)==meta['sha'] and meta['protocol']==c['protocol']
        rows=meta['rows']
        assert [r['train/updates'] for r in rows]==list(range(100,3001,100))
        assert all(np.isfinite(v) for r in rows for v in r.values())
        models[m+str(s)]={**rows[-1],'sha':meta['sha']}
        entry(m+'Fit',s,rows,'train')
    stat={};detail=['# 대응 누적 Return 차이 · 평균 Cost 및 위반율 미정의',RULE,expert]
    ep=['# 전 회차 · — 는 미정의',RULE,expert];info=[]
    for sp in SPLITS:
        stat[sp]={}
        detail+=['','## '+sp,'','|차이|누적 Return / 평균 Cost / 위반율|97.5% 구간|시드별 Return 차이|','|---|---|---|---|']
        info+=['','## '+sp,'','|방법|누적 Return / 평균 Cost / 회차 위반율|평균 회차 성공률(%)|','|---|---|---|']
        def arr(m):return np.stack([data[m,s,sp]['return'] for s in ss])
        for m in c['methods']:
            allseeds={q:np.concatenate([data[m,s,sp][q] for s in ss]) for q in data[m,ss[0],sp]}
            mean=curves(allseeds)
            info+=[f"|{label(m)}|{tri(mean)}|{mean['mean_success'][-1]:.2f}|"]
            for b in dict.fromkeys(['First','Shuffle',*REF]):
                if m==b:continue
                v=stat[sp][m+'-'+b]=paired(arr(m)-arr(b))
                detail+=[f"|{label(m)} − {label(b)}|{v['mean']:+.4f} / — / —|{np.round(v['bounds'],4)}|{np.round(v['seeds'],4)}|"]
            for tag,a in [('전체',mean)]+[(s,curves(data[m,s,sp])) for s in ss]:
                ep+=['',f'## {sp} {label(m)} {tag}','','|k|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 회차 위반율|성공률(%)|','|---|---|---|---|---|---|---|---|---|']
                for t in range(k):ep+=['|'+str(t+1)+'|'+'|'.join(f'{a[b][t]:.4f}' if b in a else '—' for b in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success'))+'|']
    a=stat['OOD']['Dynamics-First'];b=stat['OOD']['Dynamics-Shuffle']
    gain=float(np.mean([models['Dynamics'+str(s)]['valid/shuffled']-models['Dynamics'+str(s)]['valid/mse'] for s in ss]))
    ok=a['mean']>=c['threshold'] and min(a['bounds'][0],b['bounds'][0],*a['seeds'],gain)>0
    verdict='재현 후보' if ok else (f"{c['threshold']} 이상 개선 주장 중단" if a['bounds'][1]<c['threshold'] else '보류')
    verdict+=f" · OOD Dynamics−First {a['mean']:+.4f} [{a['bounds'][0]:+.4f}, {a['bounds'][1]:+.4f}] · Dynamics−Shuffle {b['mean']:+.4f} [{b['bounds'][0]:+.4f}, {b['bounds'][1]:+.4f}]"
    intro=[f'# {e} · {title}','',verdict,'',RULE,expert,
         f"학습 시드 {ss} · 행동 평가 {c['eval_seed']} + 배치 시작 인덱스, ID/OOD 각 128개, K{k} H{c['H']}, 전체 이력 유지. Cost·위반율 미정의. E{src} 정책 동결. E{old} 유지군 DPT·ASTEROID 재검산.",
         f"관측 변화량 예측기별 224개 훈련, 32개 검증, 3000회 × 512. 검증 순환 코드 MSE − 실제 코드 MSE 평균 {gain:+.8f}. 전이모델별 검증값은 대응표에 있다.",
         '기존 평가 과제 재사용. 97.5% 구간은 학습 시드 고정, 대응 과제 재표집이다. 이력이 달라지면 이후 생성 후보도 달라진다. FM 고유 효과와 분리되지 않는다.',
         f'[전 회차]({e}/episodes.md) · [대응 비교]({e}/contrasts.md) · [검산]({e}/check.json) · W&B eval의 episode별 cumulative_return, success 및 train의 train/mse.']
    detail+=['','## 검증 MSE | 정상 코드 / 순환 코드']
    for name,v in models.items():detail+=["- %s %.8f / %.8f · %d train, %d validation"%(name,v['valid/mse'],v['valid/shuffled'],v['train/transitions'],v['valid/transitions'])]
    if not public:return verdict
    for name,lines in [('episodes',ep),('contrasts',detail)]:(d/(name+'.md')).write_text('\n'.join(lines)+'\n')
    write(d/'stats.json',verdict=verdict,results=stat,models=models)
    (d/'entries.json').write_text(json.dumps(entries,ensure_ascii=False,allow_nan=False))
    report(e,intro+info,verdict,paths,lambda:entries)
    try:publish([a for a in entries if pending(a)])
    except Exception:traceback.print_exc()
    from finalize import finalize
    finalize(e,e)
if __name__=='__main__':run(int(sys.argv[1]))
