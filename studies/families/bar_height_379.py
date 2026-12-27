"""E379. Pre-contact invariance of the controller, without policy evaluation."""
import fcntl,itertools,json,os,sys,subprocess,time,traceback,pickle
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import report,package
from bar_bank import MW
from main_review_watch import log as note

D=out(379)
PLAN=REPO/'research/protocols/20261223_push_height.md'
N=64
SEEDS=(2041520000,2041530000)
METH=('Native','Fixed')
JOBS=list(itertools.product(SPLITS,range(N)))
def log(msg):note('E379 '+msg)
def dst(sp,i):return raw(379,i,'Height',sp)
def meta():
    files=[PLAN,Path(__file__),P/'bar_bank.py',P/'shape_publish.py',P/'fixed_trial.py']
    files+=[MW/'metaworld'/k for k in ('sawyer_xyz_env.py','envs/sawyer_push_test_v2.py','policies/sawyer_push_test_v2_policy.py','policies/policy.py','policies/action.py')]
    return dict(experiment_id='E379',comparison_suite='push_height',comparison_variable='controller_height',
        baseline='Native',methods=METH,seeds=[379],eval_seed=SEEDS,generation_seed=2041510000,
        K=1,H=500,groups=N,trials_per_split=N*4,retained_history=False,attempt=1,
        protocol=digest(PLAN),training_budget='CPU 0 updates',tags=['E379','push-height','icrl-comparison'],
        primary='ordered native divergence and exact fixed invariance',threshold=32,expected=len(JOBS),
        trigger='128 checked arrays',evaluation_protocol='first contact prefix only',
        template='split invariants and cells',sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def guard(full=False):
    if paused(379):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(D/'registered.md')==digest(PLAN)

def inputs(sp,i):
    r=np.random.default_rng(2041510000+4*i)
    lo=.25+.375*(i%2)
    z=r.choice([-1,1])*r.uniform(lo,lo+.375,4)
    u=r.uniform(-1,1)
    x=.075*u if sp=='ID' else np.sign(u)*(.075+.025*abs(u))
    return np.array([x,r.uniform(.60,.70),r.uniform(-.1,.1)]),z,SEEDS[SPLITS.index(sp)]+i

def setup():
    global Env,Policy,mujoco
    sys.path.insert(0,str(MW))
    import mujoco
    from metaworld.envs.sawyer_push_test_v2 import SawyerPushTestEnvV2 as Env
    from metaworld.policies.sawyer_push_test_v2_policy import SawyerPushTestV2Policy as Policy
    def physical(self,ctrl,n_frames):
        d=self.data
        m=self.model
        d.ctrl[:]=ctrl
        for j in range(n_frames):
            mujoco.mj_step(m,d)
            if getattr(self,'record379',False) and self.contact379<0:
                for c in d.contact:
                    bodies=m.geom_bodyid[c.geom]
                    obj=m.body('obj').id
                    if obj in bodies and m.body_weldid[int(bodies.sum()-obj)]!=0:
                        self.contact379=j
                        break
        mujoco.mj_rnePostConstraint(m,d)
    Env._step_mujoco_simulation=physical

def prefix(q,z,seed,fixed):
    guard()
    x,y,gx=q
    np.random.seed(seed)
    env=Env(cm_offset=-.18*z)
    try:
        env.random_init=True
        task=dict(env_cls=Env,rand_vec=np.array([x,y,.02,gx,.85,.015]),partially_observable=False)
        env.set_task(SimpleNamespace(data=pickle.dumps(task)))
        o=env.reset()[0]
        env.max_path_length=2000
        ctl=Policy()
        ctl.adaptive_n=0
        ctl.wrong_offsets=[]
        ctl.external_target=np.array([x,y,.02])
        env.record379=True
        env.contact379=-1
        rows=[]
        for _ in range(500):
            obs=np.zeros_like(o)
            obs[:3]=o[:3]
            h=env.data.geom('rod').xpos[2]
            obs[6]=.02 if fixed else h
            obs[-3:]=o[-3:]
            a=ctl.get_adaptive_action(obs)
            rows.append(np.r_[obs[:3],h,obs[6],a[:3]])
            o,_,done,trunc,_=env.step(a)
            assert not env._did_see_sim_exception
            if env.contact379>=0 or done or trunc or ctl.attempt_done:break
        return np.stack(rows),env.contact379
    finally:env.close()

def measure(x):
    diff=np.ptp(x,axis=0)
    def first(v):
        ix=np.flatnonzero(v)
        return int(ix[0]) if ix.size else -1
    hand=diff[:,:3].max(1)
    cmd=diff[:,5:].max(1)
    h,c,p=map(first,(diff[:,4],cmd,hand))
    return dict(height_first=h,cmd_first=c,hand_first=p,ordered=int(0<=h<=c<p),
                hand_diff=int(p>=0),cmd_diff=int(c>=0),hand_max=float(hand.max()),cmd_max=float(cmd.max()),
                start_diff=int(p==0))
def batch(sp,i):
    guard()
    path=dst(sp,i)
    q,z,seed=inputs(sp,i)
    if not path.exists():
        seq=[prefix(q,k,seed,f) for f in (False,True) for k in z]
        n=np.array([len(r) for r,_ in seq]).reshape(2,4)
        sub=np.array([s for _,s in seq]).reshape(2,4)
        data=np.zeros((8,n.max(),8))
        for j,(r,_) in enumerate(seq):data[j,:len(r)]=r
        write(path,q=q,z=z,seed=seed,n=n,sub=sub,x=data.reshape(2,4,-1,8),
              version=mujoco.__version__,manifest=digest(D/'manifest.json'))
    with np.load(path) as a:
        assert a['manifest']==digest(D/'manifest.json') and a['seed']==seed and a['version']==mujoco.__version__
        np.testing.assert_array_equal(a['q'],q)
        np.testing.assert_array_equal(a['z'],z)
        x,n,sub=a['x'],a['n'],a['sub']
    assert n.shape==sub.shape==(2,4) and 1<=n.min()<=n.max()<=500 and np.all((-1<=sub)&(sub<5))
    assert x.shape==(2,4,n.max(),8) and np.isfinite(x).all()
    valid=np.arange(n.max())<n[:,:,None]
    assert not x[~valid].any()
    np.testing.assert_array_equal(x[0,:,0,:4],x[1,:,0,:4])
    np.testing.assert_array_equal(x[0,:,:,3],x[0,:,:,4])
    assert (x[1,:,:,4][valid[1]]==.02).all()
    return (sp,i),[dict(measure(x[j,:,:n[j].min()]),missing=int((sub[j]<0).sum()),steps=int(n[j].min())) for j in range(2)]

def verdict(t):
    if any(v['missing'] or v['start_diff'] for v in t.values()):return '보류 · 접촉 누락 또는 초기 손 불일치'
    if any(t[sp,'Fixed'][k] for sp in SPLITS for k in ('hand_diff','cmd_diff')):return '기각 · 높이 고정만으로 접촉 전 차이가 사라지지 않음'
    if all(t[sp,'Native']['ordered']>=32 for sp in SPLITS):return '지지 · 막대 높이 입력 고정으로 접촉 전 명령과 손 위치 차이 격리'
    return '보류 · 원조건의 순차 차이 기준 미달'

def publish(rows):
    keys=('hand_diff','cmd_diff','ordered','missing','start_diff','hand_max','cmd_max')
    t={}
    for sp in SPLITS:
        for j,m in enumerate(METH):
            t[sp,m]={k:(max if k.endswith('_max') else sum)(rows[sp,i][j][k] for i in range(N)) for k in keys}
    dec=verdict(t)
    rules=('[정답 참조] 시뮬레이터 기하와 숨은 중심은 환경 설정·대조용, 접촉은 기록 절단용이다. '
           '[휴리스틱] 생성은 기하마다 같은 부호의 중심 4개를 크기 구간 두 개에 기하별로 번갈아 표집한다. '
           '[휴리스틱] 수집은 중앙 접촉 하나에 손 xyz·목표·외부 중앙점·막대 높이로 접근·하강·밀기를 제어한다. '
           'Native는 실제 높이를 쓴다. [휴리스틱] Fixed는 제어 입력 높이만 0.02m로 고정한다. '
           '[휴리스틱] 분석은 조건별 네 중심 중 가장 이른 첫 접촉 직전의 손과 그 접촉을 일으킨 명령까지 비교한다. '
           '모델·학습·정책 성능 평가 없음. Fable [미확인].')
    lines=['# E379 · Push Bar 접촉 전 입력 경로 진단','',dec,'',rules,'',
           'ID·OOD 각각 64기하 × 4중심. 생성 2041510000+4g, 물리 ID 2041520000+g, OOD 2041530000+g (g=0…63). K=1 H≤500, 회차 간 이력 없음. 순차 차이는 입력 높이, 명령, 손 순서다. 높이와 명령의 동시는 허용한다. 접촉 누락은 세계 수, 나머지 빈도는 기하 수다. 최대 차이는 기하 내 단일 축 범위다. [기하별 기록](E379/cells.md)','',
           '|분할|조건|손 차이|명령 차이|순차 차이|접촉 누락|초기 손 차이|최대 손 차이(m)|최대 명령 차이|','|---|---|---|---|---|---|---|---|---|']
    for (sp,m),v in t.items():lines.append('|'+sp+'|[휴리스틱] '+m+'|'+'|'.join(f'{v[k]:.9g}' for k in keys)+'|')
    cells=['# E379 · 기하별 점검, 최초 차이 −1은 없음',rules,'','|split|g|method|'+'|'.join(rows['ID',0][0])+'|','|---|---|---|'+'---|'*len(rows['ID',0][0])]
    for sp,i in JOBS:
        for m,row in zip(METH,rows[sp,i]):cells.append(f'|{sp}|{i}|[휴리스틱] {m}|'+'|'.join(map(str,row.values()))+'|')
    (D/'cells.md').write_text('\n'.join(cells)+'\n')
    jobs=[]
    for m in METH:
        vals={sp+'/'+k:v for sp in SPLITS for k,v in t[sp,m].items()}
        md,series=package('E379','Push height','Native',m,379,[vals],eval_seed=list(SEEDS),K=1,H=500,
            history='no past episodes',trials_per_split=N*4,rules=rules,attempts=1)
        md['config'].update(comparison_suite='push_height',comparison_variable='controller_height')
        jobs.append((md,series))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E379',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)

def pipeline():
    guard(True)
    rows={}
    with ProcessPoolExecutor(6,initializer=setup) as pool:
        pending=[pool.submit(batch,*j) for j in JOBS]
        for job in as_completed(pending):
            cell,val=job.result()
            rows[cell]=val
            if len(rows)%4==0:log(f'{len(rows)}/{len(JOBS)} 확인')
    assert set(rows)==set(JOBS)
    guard(True)
    assert set((ROOT/'raw').glob('E379-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(rows)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
        log('W&B 동기화 오류. 검산 보고서는 발행하고 누락 기록만 복구한다.')
    guard(True)
    from finalize import finalize
    finalize('E379','E379')
    log('발행 완료')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E379-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        guard(True)
        assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
