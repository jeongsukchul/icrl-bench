"""E234 only. Retrieve frozen within-host paired groups and publish after verification."""
import fcntl, traceback, subprocess, sys
from dp234 import *
from handoff_report import paired,decide,cumulative,fmt,interval,metrics,curves,package,report,publish,pending
from handoff_pull import ssh,HOST,B
REMOTE='icrl_e234_20261221'
RULE='[혼합 · 휴리스틱 포함] [휴리스틱] 평가 때 최초 성공 회차 이후 지정한 시드로 한 번 전환한다. 미발견은 그대로 유지한다.'
EXPERT='[훈련 전용 정답 참조] 전체 지도를 아는 Teacher. [휴리스틱] ASTEROID는 초기 학습 자료에 전문가 시연을 사용했다.'
TITLE='DarkPoint seed handoff'
SLOTS={'ASTEROID':'GPU-466525b4-2de5-bd97-8331-b04081b9e067','DPT':'GPU-466525b4-2de5-bd97-8331-b04081b9e067','FM':'GPU-7b7f8098-505e-1656-7bfa-b192ec72f97f'}
def read(s,d,t,sp):
    with np.load(file(s,d,t,sp)) as f:x=dict(f)
    assert (x['seed'],x['method'],x['recipient_seed'],x['split'],x['protocol'],x['eval_seed'],x['uuid'])==(s,d,t,sp,digest(PLAN),ES,SLOTS[d])
    for k in F:assert x[k].shape==(256,20) and np.isfinite(x[k]).all()
    assert ((x['length']>=1)&(x['length']<=75)).all() and (x['cost']>=0).all()
    np.testing.assert_array_equal(x['success'],x['reward'])
    np.testing.assert_array_equal(prefix(x['success']),x['common'])
    with np.load(raw(178,s,d,sp)) as f:
        assert f['eval_seed']==ES
        for k in G:np.testing.assert_array_equal(x[k],f[k])
    if t:
        with np.load(file(s,d,0,sp)) as parent:
            for k in ('stamp','common'):np.testing.assert_array_equal(x[k],parent[k])
            mask=x['common']
            for k in F:np.testing.assert_array_equal(x[k][mask],parent[k][mask])
    else:
        assert x['actions'].shape==(256,20,75,2) and not x['actions'][~x['common']].any()
        assert np.isfinite(x['actions']).all()
    return metrics(x)

def entry(s,d,t,data):
    rows=[dict(episode=k+1) for k in range(20)]
    for sp,v in data.items():
        for k,row in enumerate(rows):row[sp+'/episode']=k+1
        for name,seq in curves(v).items():
            for row,num in zip(rows,seq):row[sp+'/'+name]=float(num)
    meta,_=package('E234',TITLE,'ASTEROID',tag(s,d,d,t),s,rows,donor=d,recipient=d,recipient_seed=t,
                   environment='DarkPoint',eval_seed=ES,trials_per_split=256,K=20,H=75,retained_history=True,
                   evaluation_protocol=PLAN.name,protocol_sha=digest(PLAN),source_experiment='E178',heuristic=RULE,expert=EXPERT,
                   device=SLOTS[d])
    meta['job_type']='eval'
    meta['tags']+=['paired-eval','frozen','seed-crossover','heuristic-switch']
    meta['config'].update(comparison_suite=TITLE,comparison_variable='recipient training seed',training_budget='frozen')
    return meta,rows

def build(db):
    rng=np.random.default_rng(234)
    primary={}
    table=['|분할|방법|쌍별 지도 수|성공률 차이 %p [95%]|다음 Return / Cost / 위반율 차이(%p)|빈 재표집|','|---|---|---|---|---|---|']
    overall=['|분할|방법|동일 시드|다른 시드|유지−교체|수집과 동일 시드 재생 간 보상 불일치|','|---|---|---|---|---|---|']
    episodes=['# 전체 회차','',RULE,'','|분할|방법|후속|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|회차 위반 %|','|---|---|---|---|---|---|---|---|---|---|---|']
    contrasts=['# 대응 비교','',RULE,'','다음 회차 유지−교체. 각 차이는 Return / Cost / 위반율(%p). 동일 시점은 두 수집자의 최초 성공 회차가 같았던 부분집합이다.','',
               '|분할|방법|시드 쌍|건수|차이|동일 시점 수|동일 시점 차이|','|---|---|---|---|---|---|---|']
    base=['','전체 지도에서 동일 시드를 유지한 방법 간 K20 차이. 누적 Return / 평균 Cost / 위반율(%p).','']
    seeds=['# 시드별 결과','',RULE,'','|분할|방법|수집|후속|누적 Return / 평균 Cost / 위반율(%)|','|---|---|---|---|---|']
    for sp in SPLITS:
        w=np.array([np.bincount(a,minlength=256) for a in rng.integers(0,256,(4000,256))],float)
        x={(s,d,d,t):db[s,d,t,sp] for s,d,t in product(SEEDS,M,SEEDS)}
        for d in M:
            study=paired(x,d,w)
            if d=='ASTEROID':primary[sp]=study
            rr,mean,ci,per,empty=study
            counts='/'.join(str(r[2]) for r in rr)
            table.append(f'|{sp}|{d}|{counts}|{interval(ci)}|{fmt(mean)}|{empty}|')
            for s,t,n,v,k,b in rr:contrasts.append(f'|{sp}|{d}|{s}–{t}|{n}|{v}|{k}|{b}|')
            for s,t in product(SEEDS,SEEDS):
                seeds.append(f'|{sp}|{d}|{s}|{t}|{fmt(cumulative(x[s,d,d,t]).mean(0))}|')
            mis=sum(np.count_nonzero(db[s,d,0,sp]['return']!=x[s,d,d,s]['return']) for s in SEEDS)
            vals=[]
            for equal,label in ((True,'유지'),(False,'다른 시드 평균')):
                groups=[x[s,d,d,t] for s,t in product(SEEDS,SEEDS) if (s==t)==equal]
                combined={k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
                vals.append(cumulative(combined).mean(0))
                c=curves(combined)
                for i in range(20):
                    row='|'.join(f'{c[k][i]:.4f}' for k in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation'))
                    episodes.append(f'|{sp}|{d}|{label}|{i+1}|{row}|')
            overall.append(f'|{sp}|{d}|{fmt(vals[0])}|{fmt(vals[1])}|{fmt(vals[0]-vals[1])}|{mis}/15360|')
        for a,b in [('ASTEROID','DPT'),('FM','ASTEROID'),('FM','DPT')]:
            gap=np.mean([cumulative(x[s,a,a,s])-cumulative(x[s,b,b,s]) for s in SEEDS],axis=(0,1))
            base.append(f'- {sp} {a}−{b} {fmt(gap)}')
    verdict=decide(primary)
    info=['# E234 · 원본 DarkPoint 첫 성공 이후 동일 방법의 학습 시드 교체','',verdict,'',RULE,EXPERT,'',
          'E178 동결. 학습 42·43·44, 평가 2026124178, ID·OOD 각 256지도, K20 H75. 전 이력 유지, 매회 예산 복원. 위치·위험 지도 정답은 추론에서 숨김. 방법별 동일 A6000에서 수집·재생을 수행했다.',
          '','19회까지 두 수집자 모두 발견한 지도에 한정한 유지−교체다. 양방향, 세 시드 쌍 균등 평균. ASTEROID가 주대조이며 DPT와 FM은 보조다. 대응 지도 4천 회 재표집 구간에 학습 시드 변동은 반영하지 않았다.',
          '',*table,'','미발견 포함 K20 누적 Return / 평균 Cost / 회차 위반율(%). 차이는 위반율을 %p로 표시한다. 수집과 동일 시드 재생의 불일치는 원래 수집과 재생 경로 비교다. 주대조는 양쪽 모두 재생 경로를 썼다.','',*overall,
          '',*base,'','개발 과제 재사용. 학습 자료와 첫 성공 시점·경로가 달라 기억의 인과 효과로 해석하지 않는다. E233과 장비가 다르므로 환경 간 효과 크기를 직접 비교하지 않는다.',
          '', '[전 회차](E234/episodes.md) · [시드별](E234/seeds.md) · [대응 차이](E234/contrasts.md)']
    return verdict,info,{'episodes':episodes,'seeds':seeds,'contrasts':contrasts+base}

def remote(cmd):
    return subprocess.check_output(ssh+[HOST,'cd '+REMOTE+' && '+cmd],text=True,timeout=45)
def sync():
    folder=D/'remote'
    folder.mkdir(exist_ok=True)
    subprocess.run(['rsync','-a','--timeout=45','-e',' '.join(ssh),'--include=/*.log','--include=/*.rc',
                    '--include=/launch1/','--include=/launch1/*','--include=/runs/','--include=/runs/track_a_1215/',
                    f'--include=/{B}/',f'--include=/{B}/raw/',f'--include=/{B}/raw/E234-*.npz','--exclude=*',
                    HOST+':'+REMOTE+'/',str(folder)+'/'],check=True,timeout=80)
    new=[]
    for j in cases():
        path=file(*j)
        src=folder/B/'raw'/path.name
        if src.exists() and not path.exists():new.append((src,path))
    if new:
        hashes=remote('sha256sum '+' '.join(B+'/raw/'+p.name for _,p in new)).splitlines()
        assert len(hashes)==len(new)
        for line,(src,path) in zip(hashes,new):
            assert line.split()[0]==digest(src)
            os.link(src,path)
    for g in (1,2):
        rc=folder/f'{g}.rc'
        if rc.exists() and rc.read_text().strip()!='0':raise RuntimeError('remote worker failed '+str(g))
def finish(db,entries):
    from finalize import finalize
    paths=[file(*j) for j in cases()]
    assert [p.name for p in paths]==guard()['expected'] and len(entries)==27 and len(db)==72
    v,lines,tables=build(db)
    for name,rows in tables.items():(D/(name+'.md')).write_text('\n'.join(rows)+'\n')
    (D/'entries.json').write_text(json.dumps(entries,allow_nan=False,ensure_ascii=False))
    report('E234',lines,v,paths,lambda:entries)
    log('E234 검산 · '+v)
    try:
        prompt='No commands. Review the verdict and limitations.\n'+PLAN.read_text()+'\n'+'\n'.join(lines+tables['contrasts'])+'\n'+(REPO/'studies/families/dp234.py').read_text()
        r=subprocess.run(['claude','-p','--model','fable','--effort','high','--tools',''],input=prompt,capture_output=True,text=True,timeout=100)
        (ROOT/'checks/E234-review.err').write_text(r.stderr+('' if r.returncode==0 else r.stdout))
        if r.returncode==0:(ROOT/'checks/E234-review.md').write_text(r.stdout)
    except Exception:traceback.print_exc()
    finalize('E234','E234')
    log('E234 완료 보고서 발행 · 사전 기준에 따른 검산 완료')
def watch():
    db={};entries={};fail=0
    while True:
        try:guard()
        except SystemExit:
            remote('touch PAUSE')
            return
        try:
            sync()
            fail=0
        except (OSError,subprocess.SubprocessError):
            fail+=1
            if fail>=6:raise
            time.sleep(25)
            continue
        old=len(db)
        for j in cases():
            if j not in db and file(*j).exists():db[j]=read(*j)
        if len(db)>old:log(f'E234 A6000 · {len(db)}/72개 수집·재생 배열 검산')
        for s,d,t in product(SEEDS,M,SEEDS):
            if (s,d,t) not in entries and all((s,d,t,sp) in db for sp in SPLITS):
                entries[s,d,t]=entry(s,d,t,{sp:db[s,d,t,sp] for sp in SPLITS})
        if len(db)>old:
            try:publish([v for v in entries.values() if pending(v)])
            except Exception:traceback.print_exc()
        if len(db)==72:
            finish(db,list(entries.values()))
            return
        time.sleep(20)
if __name__=='__main__':
    with (D/'watch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:watch()
        except Exception:
            log('E234 중단 · logs/E234-watch.log 실행 및 검산 오류 확인')
            raise
