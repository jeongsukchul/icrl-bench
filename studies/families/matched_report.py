"""Paired seed/world checks, per-episode results and one local report per study."""
import sys,time,traceback,subprocess,fcntl
from matched_spec import *
from matched_fit import history
from length_finish import publish,pending
from shape_publish import package,report
from commit_report import metrics
from results import curves

def job(i,s,m,c,rows,kind):
    tag='Fit'+m if kind=='train' else m
    meta,_=package('E'+str(i),label(i),c['baseline'],tag,s,rows,environment=c['task'],eval_seed=c['eval_seed'],
        trials_per_split=128,K=c['K'],H=c['H'],retained_history=True,protocol_sha=c['protocol'],evaluation_protocol=PLAN.name,
        labels=c['labels'],batch_size=c['batch_size'],source_experiment='E'+str(BASE[i]),expert=c['expert'])
    meta['job_type']=kind
    meta['tags']+=c['tags']
    meta['name']=f'E{i} · {m} · s{s}'
    meta['config'].update(method=m,**{k:c[k] for k in ('updates','training_budget','comparison_suite','comparison_variable')})
    if m in c['reused']:meta['config'].update(updates=0,training_budget='reused frozen reference')
    elif i!=231:
        d=modeldir(i,s)
        proof=read(d/'history.json')
        meta['config'].update(collector=proof['collector'],assignment=read(d/(m+'.coverage'))['assignment'],
                              schedule='uniform' if m in REPLAY else 'stage',cache_sha=digest(d/'history.json'))
    return meta,rows

def entries(i,c,s,m,refs,data):
    rows=[dict(episode=j+1) for j in range(c['K'])]
    for sp in c['splits']:
        with np.load(raw(i,s,m,sp)) as f:d=dict(f)
        assert d['seed']==s and d['split']==sp and d['method']==m and d['protocol']==c['protocol'] and d['eval_seed']==c['eval_seed']
        assert d['reward'].shape==d['length'].shape==d['success'].shape==(128,c['K'])
        assert ((d['length']>0)&(d['length']<=c['H'])).all()
        for k,v in d.items():
            if v.dtype.kind in 'fc':assert np.isfinite(v).all()
            if k in ('world','source','keys','starts','pots','stones'):np.testing.assert_array_equal(refs.setdefault((sp,k),v),v)
        if m in c['reused'] or (i==231 and m=='FM'):
            for k,v in anchor(i,s,m,sp).items():
                if k not in ('protocol','seconds'):np.testing.assert_array_equal(d[k],v)
        if i==231:
            assert d['action'].shape==(128,10,20) and (d['length']==20).all()
            assert (d['submissions']<=3).all() and (d['potions']<=12).all()
            np.testing.assert_array_equal(d['reward'],d['step_reward'].sum(2))
            np.testing.assert_array_equal(d['success'],(d['step_reward']==15).any(2))
        elif i==227:np.testing.assert_array_equal(d['success'],d['reward']>0)
        else:np.testing.assert_array_equal(d['success'],d['progress']==(3 if i==230 else 2))
        data[sp,s,m]=metrics(d)
        for t,row in enumerate(rows):row[sp+'/episode']=t+1
        for k,v in curves(data[sp,s,m]).items():
            for t,y in enumerate(v):rows[t][sp+'/'+k]=float(y)
    jobs=[job(i,s,m,c,rows,'eval')]
    if i!=231 and m!='DPT':
        path=modeldir(i,s)
        fit=read(path/(m+'.json'))
        cov=read(path/(m+'.coverage'))
        proof=read(path/'history.json')
        assert cov['labels']==c['labels'] and cov['assignment']==proof['uniform' if m in REPLAY else 'assignment']
        assert fit['sha']==digest(path/(m+'.msgpack')) and fit['protocol']==c['protocol']
        assert all(r['train/updates']==4000*j//c['K'] and r['train/labels']==(c['labels'] if m in REPLAY else j*c['labels']//c['K'])
                   for j,r in enumerate(fit['rows'],1)) and len(fit['rows'])==c['K']
        jobs.append(job(i,s,m,c,fit['rows'],'train'))
    return jobs

def table(header):return ['|'+header+'|','|'+('---|'*(1+header.count('|')))]
def line(*a):return '|'+'|'.join(f'{v:.4f}' if isinstance(v,float) else str(v) for v in a)+'|'
def build(i):
    c=guard(i)
    folder=out(i)
    seeds=c['seeds']
    methods=c['methods']
    paths=[];jobs=[];data={};refs={}
    proof=[]
    for s in seeds:
        if i!=231:
            p=history(i,s)
            proof.append(f"- s{s} 원 수집자 가중치 일치 {p['exact']} · 입력 및 순서 기록 \`{digest(modeldir(i,s)/'history.json')}\`")
        for m in methods:
            jobs+=entries(i,c,s,m,refs,data)
            paths.extend(raw(i,s,m,sp) for sp in c['splits'])
    assert len(paths)==len(set(paths))==c['expected_split_files']
    res=table('분할|방법|누적 Return|평균 Cost|회차 위반율|회차 성공 %|발견 %')
    eps=table('분할|방법|회차|Return|Cost|위반율|누적 Return|누적 Cost|평균 Cost|누적 위반율|회차 성공 %|발견 %')
    per=table('분할|방법|시드|누적 Return|평균 Cost|위반율|회차 성공 %')
    diff=table('분할|대조|Δ 누적 Return|과제 95% 구간|시드별 Δ|Δ Cost|Δ 위반율')
    draws=np.random.default_rng(c['eval_seed']).integers(128,size=(4000,128))
    stats={}
    for sp in c['splits']:
        vals={}
        for m in methods:
            group=[data[sp,s,m] for s in seeds]
            v=curves({k:np.concatenate([d[k] for d in group]) for k in group[0]})
            vals[m]=np.stack([d['return'].sum(1) for d in group])
            for s,d in zip(seeds,group):
                per.append(line(sp,m,s,d['return'].sum(1).mean(),'—','—',d['success'].mean()))
            res.append(line(sp,m,vals[m].mean(),'—','—',v['mean_success'][-1],v['discovered'][-1]))
            for t in range(c['K']):
                eps.append(line(sp,m,t+1,v['return'][t],'—','—',v['cumulative_return'][t],'—','—','—',v['success'][t],v['discovered'][t]))
        primary=[]
        pairs=[]
        if i==231:primary=[('FM','Shift')]
        else:
            for suffix in ('Stage',''):
                vals['Dist'+suffix]=np.mean([vals[m+suffix] for m in METHODS[3:]],0)
                primary.append(('Dist'+suffix,'Point'+suffix))
                for m in METHODS[2:]:
                    old='Original'+m
                    vals[old]=np.stack([anchor(i,s,m,sp)['reward'].sum(1) for s in seeds])
                    pairs.append((m+suffix,old))
            pairs.extend((m,m+'Stage') for m in METHODS[2:])
        pairs+=list(product(methods,methods))
        for a,b in dict.fromkeys(primary+pairs):
            if a==b:continue
            delta=vals[a]-vals[b]
            lo,hi=np.quantile(delta.mean(0)[draws].mean(1),[.025,.975])
            by=delta.mean(1)
            stats[sp,a,b]=(delta.mean(),lo,hi,by.min())
            diff.append(line(sp,a+'−'+b,delta.mean(),f'[{lo:+.4f}, {hi:+.4f}]',', '.join(f'{v:+.4f}' for v in by),'—','—'))
    claims=[]
    main,other=('ID','OOD') if i==231 else ('OOD','ID')
    for a,b in primary:
        v,l,h,low=stats[main,a,b]
        margin=c['threshold']
        result='후속 검증 후보' if v>=margin and l>0 and low>0 and stats[other,a,b][0]>=-margin else '해당 규모 확대 중단' if h<margin else '보류'
        claims.append(f'{main} {a}−{b} {v:+.4f} [{l:+.4f}, {h:+.4f}] · 기준 {margin} · {result}')
    verdict=' / '.join(claims)
    for name,lines in [('episodes',eps),('seeds',per),('contrasts',diff),('summary',res)]:
        (folder/(name+'.md')).write_text('\n'.join(lines)+'\n')
    notes=['# E'+str(i)+' · '+label(i),'',verdict,'',
        f"시드 {seeds}, 평가 {c['eval_seed']}, 각 분할 128과제, K{c['K']} H{c['H']}. 회차 간 이력 유지. 비용과 예산이 정의되지 않아 —로 표시한다.",
        '',c['expert'],'',
        '원래 평가 과제 재사용. 구간은 시드 평균 후 과제별 대응 재표집 4,000회이며 학습 시드 변동과 다중 비교를 반영하지 않는다. 확대 중단은 동등성 판정이 아니다.','']
    if i==231:
        notes+=['E209 모델 고정. DPT·ASTEROID·Replay·Point·Gaussian·GMM4는 원본 검산 재사용. FM은 전 행동 재현. 아래 개입은 배포 정책이 아닌 진단이다.',
                '','[혼합 · 휴리스틱 포함] [휴리스틱] Drop은 추론에서 z attention을 생략한다. [휴리스틱] Zero는 z 토큰을 0으로 바꾼다. [휴리스틱] Shift는 같은 시점의 다른 과제 z로 순환 교체한다. [휴리스틱] UsePoint·UseGaussian·UseGMM4는 동일한 공개 이력을 해당 인코더로 읽고 FM 제어기에 입력한다. 각 분기는 이후 독립 주행하므로 경로 변화와 입력 분포 이동이 포함된다.','']
    else:
        notes+=['DPT는 원본 고정 자료 기준. ASTEROID는 첫 단계 전문가 시연 이후 학생 이력을 수집한다. Stage는 누적 재생, 나머지 네 추정기와 직접 행동 Replay는 동일 전체 순열 재생이다. Dist는 Gaussian·GMM4·FM 성적 평균이다. Original은 원본 고정 자료로 학습한 각 방법이다.',
                '',f"방법당 {c['labels']}개 행동 라벨과 4,000×64 업데이트. 추정기는 추가 context 정답을 감독받는다. 모든 방법이 공개 이력을 직접 참조한다.",'',*proof,'']
        if i!=227:notes+=['[휴리스틱] 훈련 시 층별 추출한 라벨 시점이 중복되면 후속 시점을 한 칸 보정한다.','']
    notes += [f'[전 회차](E{i}/episodes.md) · [시드별](E{i}/seeds.md) · [모든 대응 차이](E{i}/contrasts.md)','',
        'W&B에서 config.method로 그룹화하고 job_type=eval에서 분할별 cumulative_return과 success를 비교한다.','']
    (folder/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    report(f'E{i}',notes+res,verdict,paths,lambda:jobs)
    return jobs

def finish(i):
    from finalize import finalize
    jobs=build(i)
    text='Read only, no commands. Critique the conclusions and controls.\n'+PLAN.read_text()+'\n'+(out(i)/'draft.md').read_text()[:5000]
    try:
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=text,capture_output=True,text=True,timeout=90)
        (ROOT/f'checks/E{i}-review.err').write_text(r.stderr+('' if not r.returncode else r.stdout))
        if not r.returncode:(ROOT/f'checks/E{i}-review.md').write_text(r.stdout)
    except (OSError,subprocess.TimeoutExpired) as exc:print(exc)
    for _ in range(8):
        if not any(pending(j) for j in jobs):break
        time.sleep(4)
    finalize(f'E{i}',f'E{i}')

def watch(stream):
    done=set()
    while True:
        batch=[];left=False
        for i in reversed(BASE):
            if not stream and (ROOT/f'reports/E{i}.md').exists():continue
            try:
                c=guard(i)
                for s,m in product(c['seeds'],c['methods']):
                    if (i,s,m) in done:continue
                    if not all(raw(i,s,m,sp).exists() for sp in c['splits']):
                        left=True
                        continue
                    if stream:
                        for j in entries(i,c,s,m,{},{}):
                            if pending(j):batch.append(j)
                        if any(pending(j) for j in batch):continue
                    done.add((i,s,m))
                if not stream and all((i,s,m) in done for s,m in product(c['seeds'],c['methods'])):finish(i)
            except Exception:
                left=True
                traceback.print_exc()
        if batch:
            try:publish(batch)
            except Exception:traceback.print_exc();time.sleep(30)
        elif not left:return
        else:time.sleep(10)
if __name__=='__main__':
    stream='--stream' in sys.argv
    with (ROOT/'logs'/('matched-stream.lock' if stream else 'matched-report.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(stream)
