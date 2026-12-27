from bar_mask import *
from shape_publish import package,report
def publish():
    verify()
    assert set((ROOT/'raw').glob('E314-*.npz'))==set(paths())
    desc=PLAN.read_text().split('## 자료와 규칙')[1].split('## 판정')[0].strip()
    data={};jobs=[];stats={}
    curves=['# E314 · 전 회차 · 전 정책 [혼합 · 휴리스틱 포함], Truth [정답 참조]',desc,'',
      '|분할|방법|시드|k|시도 수|시도 성공률 %|시도 Return|누적 성공률 %|누적 Return|평균 Cost|위반율|',
      '|---|---|---|---|---|---|---|---|---|---|---|']
    budget=['|방법|시드|라벨|학생 전이|손실 표본|두 번째 질의|학습 초|','|---|---|---|---|---|---|---|']
    def pack(m,s,kind,rows):
        md,records=package('E314','Push mask','DPT',m,s,rows,K=2,H=500,history='retain',eval_seed=ES,
                           trials_per_split=256,rules=desc)
        md['config']['attempt']=2 if m.endswith('Mask') else 1
        md['job_type']=kind
        md['id']+=kind
        md['config'].update(comparison_suite='push_mask',comparison_variable='geometry_input',
            training_budget='384 labels, 1200x128' if m.endswith('Mask') else '384 references' if m.startswith('Nearest') else 'privileged' if m=='Truth' else 'E306 frozen',
            updates=1200 if m.endswith('Mask') else 0)
        jobs.append((md,records))
    with np.load(src.D/'train.npz') as b:refq=b['q'];lab=label(b['z']);ref=b['y'][:,6]
    for s in SEEDS:
        for fam in FITS:
            h=read(D/f'{fam}Mask-{s}.json')
            old=read(src.D/f'{fam}-{s}.json')
            assert h['schedule']==old['schedule']
            if fam!='ASTEROID':assert h['second']==old['second'] and h['history']==old['history']
            stats[s,fam]=h
            assert h['labels']==384 and h['draws']==153600 and h['schedule']==stats[s,'DPT']['schedule']
            assert h['student']==(768 if fam=='ASTEROID' else 0)
            hist=np.array(h['history'])
            if fam=='ASTEROID':
                assert hist.shape==(3,384) and np.array_equal(hist[0],lab) and hist.min()>=0 and hist.max()<13
            else:
                assert hist.shape==(1,384) and (hist==6).all() and h['second']==stats[s,'DPT']['second']
            assert len(h['logs'])==24 and h['logs'][-1][0]==1200
            budget.append(f"|{fam}Mask|{s}|384|{h['student']}|153600|{h['second']}|{h['seconds']:.2f}|")
            pack(fam+'Mask',s,'train',[dict(update=u,loss=l) for u,l in h['logs']])
        for m in METHODS:
            rows=[{},{}]
            for sp in SPLITS:
                with np.load(dst(s,m,sp)) as b,np.load(D/(sp+'.npz')) as bank:
                    assert b['seed']==s and b['method']==m and b['split']==sp
                    assert b['model']==digest(source(s,m,sp)) and b['manifest']==digest(D/'manifest.json' if m.endswith('Mask') else D/'attempt1/manifest.json')
                    assert b['bank']==digest(D/(sp+'.npz')) and np.array_equal(b['world'],bank['seed'])
                    a=b['choice'];z=b['samples']
                    assert a.shape==(256,2) and (a[:,0]==6).all() and (a<13).all() and (a>=-1).all()
                    active=a>=0
                    assert np.array_equal(active,b['active']) and np.array_equal(~active[:,1],bank['hit'][:,6])
                    valid=active[:,1]
                    assert np.isfinite(z).all()
                    key=m[:-4] if m.endswith('Mask') else m
                    assert b['replay']==18 and bool(b['masked'])==(key!=m)
                    if key!=m:assert not b['geometry'].any()
                    else:np.testing.assert_allclose(b['geometry'],(bank['q']-[0,.65,0])/[.1,.05,.1],atol=3e-6)
                    if key not in ('ASTEROID','DPT'):
                        if key=='Truth':pred=label(bank['z'])
                        elif key.startswith('Nearest'):
                            diff=(ref[None]-bank['y'][:,None,6])/[.2,.2,1,1]
                            d=(diff**2).sum(2)
                            if key=='NearestFull':d+=(((refq[None]-bank['q'][:,None])/[.1,.05,.1])**2).sum(2)
                            pred=lab[d.argmin(1)]
                        elif key in ('FMMode','GaussianMode'):pred=mode(z)
                        elif key=='FMMean':pred=label(z.mean(1))
                        else:pred=label(z[:,0])
                        np.testing.assert_array_equal(pred[valid],a[valid,1])
                    if key in ('FMOne','FMMean'):
                        with np.load(dst(s,'FMMode'+m[len(key):],sp)) as other:np.testing.assert_array_equal(other['samples'],z)
                    p=dist(a)
                    hit=np.einsum('nka,na->nk',p,bank['hit'])
                    ret=np.einsum('nka,na->nk',p,bank['ret'])
                    np.testing.assert_array_equal(b['success'],hit)
                    np.testing.assert_allclose(b['returns'],ret)
                    succ=100*hit.cumsum(1)
                    total=ret.cumsum(1)
                    rand=100*np.einsum('nka,na->n',randomize(p),bank['hit'])
                    data[s,m,sp]=np.stack([succ[:,1],total[:,1],succ[:,1]-rand,succ[:,0]],1)
                    for k in range(2):
                        h=active[:,k]
                        score,ok=ret[h,k].mean(),100*hit[h,k].mean()
                        r,sr=total[:,k].mean(),succ[:,k].mean()
                        rows[k].update({sp+'/'+key:float(val) for key,val in dict(episode=k+1,attempts=h.sum(),success=ok,
                            **{'return':score},cumulative_success=sr,cumulative_return=r).items()})
                        curves.append(f'|{sp}|{m}|{s}|{k+1}|{h.sum()}|{ok:.3f}|{score:.4f}|{sr:.3f}|{r:.4f}|—|—|')
            pack(m,s,'eval',rows)
    entries={}
    table=['|분할|방법|1회 성공률 %|2회 내 성공률 %|누적 Return|평균 Cost|위반율|배정 이득 %p|','|---|---|---|---|---|---|---|---|']
    pairs=['# E314 · 대응 차이 · 전 정책 [혼합 · 휴리스틱 포함], Truth 및 배정 진단 [정답 참조]',desc,'',
           '|분할|대조|지표|평균|95% 구간|52 / 53 / 54|평균 Cost|위반율|','|---|---|---|---|---|---|---|---|']
    for j,t in enumerate(SPLITS):
        ix=np.random.default_rng(2027280314+j).integers(128,size=(10000,128))
        counts=np.stack([np.bincount(v,minlength=128) for v in ix])/128
        by={m:np.stack([data[s,m,t] for s in SEEDS]).reshape(3,128,2,4).mean(2) for m in METHODS}
        def add(key,metric,v):
            seed=v.mean(1)
            lo,hi=np.quantile(counts@v.mean(0),[.025,.975])
            entries[f'{t}/{key}/{metric}']=dict(mean=float(seed.mean()),lo=float(lo),hi=float(hi),seeds=seed.tolist())
            series=' / '.join(f'{u:+.4f}' for u in seed)
            pairs.append(f'|{t}|{key}|{metric}|{seed.mean():+.4f}|[{lo:+.4f}, {hi:+.4f}]|{series}|—|—|')
        for m,v in by.items():
            sr,r,g,first=v.mean((0,1))
            table.append(f'|{t}|{m}|{first:.3f}|{sr:.3f}|{r:.4f}|—|—|{g:+.3f}|')
            add(m,'assignment',v[:,:,2])
        for a,b in itertools.combinations(METHODS[::-1],2):
            for i,metric in enumerate(('success_pp','return')):add(a+'-'+b,metric,by[a][:,:,i]-by[b][:,:,i])
    def gap(a,b,t='OOD'):return entries[f'{t}/{a}-{b}/success_pp']
    g=gap('DPTMask','DPT')
    if g['mean']>=5 and gap('DPTMask','DPT','ID')['mean']>=0 and min(g['lo'],*g['seeds'])>0:
        verdict='지지 · 직접 행동의 좌표 제거 효과'
    elif g['hi']<5:verdict='미달 · 직접 행동의 좌표 제거 실용 크기 미달'
    else:verdict='보류 · 직접 행동의 좌표 제거 기준 미충족'
    lines=['# E314 · Push Bar 좌표 입력과 반응 전용 학습','',verdict,'',
         '초기 실행에서 학습 기록 모듈 누락으로 첫 DPT 저장에 실패했다. [기술 기록](E314/technical.md). 기존 원 정책 60건은 보존했다.',
         '주대조는 OOD DPTMask−DPT다. [전 회차](E314/episodes.md) · [대응 차이](E314/contrasts.md)',
         '시도별 값은 시도자 기준, 누적은 전체 기준이다. 고정 시드 평균 후 분할별 128쌍을 1만 회 대응 재표집했다.','',desc,'',
         '전 정책 [혼합 · 휴리스틱 포함], Truth와 배정 진단은 [정답 참조].','',*table,'']
    for t in SPLITS:
        comparisons=[(m+'Mask',m) for m in src.METHODS[2:]]+[('Nearest','NearestFull'),('DPTMask','Nearest')]
        comparisons.extend(('FMModeMask',m+'Mask') for m in ('DPT','ASTEROID','Point','GaussianMode','FMMean'))
        for a,b in comparisons:
            v=gap(a,b,t)
            lines.append(f"- {t} {a}−{b} {v['mean']:+.3f}%p [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    guard()
    lines+=['',*budget,'','로컬 W&B train/update 및 loss, eval ID·OOD/cumulative_success 및 cumulative_return.']
    write(D/'statistics.json',**entries)
    (D/'episodes.md').write_text('\n'.join(curves)+'\n')
    (D/'contrasts.md').write_text('\n'.join(pairs)+'\n')
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E314',lines,verdict,paths(),lambda:jobs)
    log(verdict)
