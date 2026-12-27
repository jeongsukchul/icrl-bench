"""Single-owner dispatch for registered, finite paired comparisons. No shell from manifests."""
import fcntl,subprocess as sub,sys,time,os,traceback
from fixed_trial import *
from fixed_sync import remote,pull
from main_review_watch import log
L=ROOT/'logs'
D=ROOT/'reports/main-dispatch'
J=D/'state.json'
Q=[242,245,247,243,244,246,248,249]
DEV={'A6000':('1','2','3'),'V100':tuple('0124567')}
def key(i,m):return f'E{i}-{m}'
def full(i,m,c):return all(path(i,m,*q).exists() for q in pairs(c))
def inventory(kind):
    query='nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits'
    data=sub.check_output(remote(query) if kind=='A6000' else query.split(),timeout=16,text=True)
    for row in data.splitlines():
        idx,name,mem,util=map(str.strip,row.split(','))
        if idx in DEV[kind] and kind in name and '4500' not in name and int(mem)<128 and int(util)==0:yield idx
def launch(i,m,kind,idx):
    if i not in BASE or m not in ARMS or idx not in DEV.get(kind,()) or guard(i)['gpu']!=kind:
        raise ValueError('unregistered job or device')
    if kind=='A6000':return remote(f'bash studies/families/fixed_a6000.sh {idx} {m} {i}')
    return ['bash',str(P/'commit_gpu.sh'),idx,f'E{i}-{900+ARMS.index(m)}','fixed_trial.py',str(i),m]
def dashboard(state,cfg):
    rows=['# 메인 연구 진행표','',time.strftime('%F %T KST')+' · [설계](E242/registered.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          '각 방법은 시드 3×3과 ID·OOD를 모두 포함한다. [혼합 · 휴리스틱 포함] [휴리스틱] 1회차 종료 후 한 번 교체하거나 유지한다. 원격 수는 검산을 위해 전송한 파일 기준이다.','',
          '|실험|과제|장비|ASTEROID|DPT|FM|원자료|결과|','|---|---|---|---|---|---|---|---|']
    for i,c in cfg.items():
        def show(m):
            if out(i).with_suffix('.md').exists():return '검산 완료'
            v=state.get(key(i,m),{})
            return v.get('state','대기')+' '+v.get('device','')
        count=sum(path(i,m,*q).exists() for m in ARMS for q in pairs(c))
        flag=f'[보고서](../E{i}.md)' if out(i).with_suffix('.md').exists() else show('report')
        rows.append('|'+ '|'.join([f'[E{i}](../E{i}/manifest.json)',c['comparison_suite'],c['gpu'],*map(show,ARMS),str(count)+'/54',flag])+'|')
    rows+=['','Door는 CPU 별도로 [E241](../E241/status.md)에 기록한다. 실행·오류·검토는 [진행 로그](../../../RESEARCH.log)에 남긴다.']
    tmp=D/'status.tmp';tmp.write_text('\n'.join(rows)+'\n');tmp.replace(D/'status.md')
    write(J,**state)
def run(dry=False):
    if not __debug__:raise RuntimeError('Enable input validation')
    D.mkdir(exist_ok=True)
    lock=(D/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg={i:guard(i) for i in Q}
    state=read(J) if J.exists() else {}
    active={};cool={};prev={}
    def mark(i,m,phase,device='',pid=0):
        old=state.get(key(i,m),{})
        elapsed=max(0,time.time()-old.get('timestamp',time.time()))
        state[key(i,m)]=dict(state=phase,device=device,pid=pid,timestamp=time.time(),elapsed_sec=round(elapsed,2))
        log(f'E{i} {m} {phase} {device} · {elapsed:.0f}s')
        write(J,**state)
    def failed(i):return any(state.get(key(i,m),{}).get('state')=='격리' for m in (*ARMS,'report'))
    def done(i):return out(i).with_suffix('.md').exists()
    def todos(kind):
        for m in ARMS:
            for i in Q:
                if cfg[i]['gpu']!=kind or paused(i) or done(i) or failed(i):continue
                if (i,m) in active or full(i,m,cfg[i]):continue
                yield i,m
    if dry:
        for kind in DEV:print(kind,list(inventory(kind)),list(todos(kind)))
        dashboard(state,cfg);return
    if not (P/'fixed_report.py').is_file():raise RuntimeError('reporter missing')
    for v in state.values():
        if v['state']=='실행' and v['pid'] and os.path.exists('/proc/'+str(v['pid'])):raise RuntimeError('running child, inspect first')
    def start(i,m,args,dev):
        with (L/f'E{i}-pipeline.log').open('a') as f:
            print(time.strftime('%F %T'),m,dev,flush=True,file=f)
            proc=sub.Popen(args,stdout=f,stderr=sub.STDOUT,stdin=sub.DEVNULL)
        active[i,m]=(proc,dev)
        mark(i,m,'실행',dev,proc.pid)
    for i in Q:
        ticket=ROOT/f'chat/main-review/E{i}.json'
        if not ticket.exists() and not done(i):sub.run([sys.executable,str(P/'main_review_watch.py'),'enroll',f'E{i}',str(os.getpid())],check=True)
    while True:
        for (i,m),(proc,dev) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            del active[i,m]
            if rc==8 and m!='report':
                cool[dev]=time.time()+60;mark(i,m,'잠금대기',dev);continue
            try:
                if rc!=0:raise RuntimeError(f'exit {rc}')
                if m=='report':assert done(i)
                else:
                    if dev.startswith('A6000'):pull(i,m)
                    assert full(i,m,cfg[i])
                mark(i,m,'완료',dev)
            except Exception:
                with (L/f'E{i}-pipeline.log').open('a') as f:traceback.print_exc(file=f)
                mark(i,m,'격리',dev)
        for i,c in cfg.items():
            if paused(i) or failed(i) or done(i):continue
            if not any(a==i for a,m in active) and all(full(i,m,c) for m in ARMS) and (P/'fixed_report.py').exists() and not any(m=='report' for a,m in active):
                start(i,'report',[sys.executable,'-Bu',str(P/'fixed_report.py'),str(i)],'CPU')
        for kind in DEV:
            queue=list(todos(kind))
            if not queue:continue
            try:available=list(inventory(kind))
            except Exception as exc:
                if time.time()-prev.get(kind,0)>300:log(kind+' 조회 실패, 배정 보류 '+str(exc)[:100]);prev[kind]=time.time()
                continue
            for idx in available:
                dev=kind+'-'+idx
                if not queue:break
                if any(dev==v[1] for v in active.values()) or cool.get(dev,0)>time.time():continue
                i,m=queue.pop(0)
                if not paused(i):start(i,m,launch(i,m,kind,idx),dev)
        dashboard(state,cfg)
        if not active and all(done(i) or failed(i) or paused(i) for i in Q):break
        time.sleep(12)
    log('현재 등록 묶음 종료 · '+str({i:'보고' if done(i) else '격리' if failed(i) else '중단' for i in Q}))
if __name__=='__main__':
    assert sys.argv[1:] in (['check'],['run'])
    run(sys.argv[1]=='check')
