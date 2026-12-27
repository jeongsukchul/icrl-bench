"""Finalize datasets separately from network publication and offline diagnostics."""
import os,sys,subprocess,fcntl,time,json
from prefix_spec import *
P=Path(__file__).parent
LOG=ROOT/'logs'
def todo(e,s):
    return [(b+c,modeldir(e,s)/(b+c+'.diag.json')) for b in bases(e)[:5] for c in cases(e)]
def diag_table(e):
    lines=[f'# E{e} · 오프라인 이력 진단','',
        '방법마다 같은 훈련 분포 8개 이력의 회차 시작점에 질의했다. 분포 모델은 같은 이력에서 64회 표집한다. 이산 과제는 행동 확률, 연속은 명령을 사용한다. 분산은 좌표 분산 합이다.',
        '첫 축의 KDE 다봉 비율은 다차원 분포 전체를 대표하지 않는다. 원거리 효과는 최근 L개를 남기고 이전 전이를 가렸을 때 같은 난수의 행동 벡터 제곱 변화량이다. 정책 오차는 연속 MSE 또는 이산 argmax 오류율이다. 평가 Return과 분리한 진단이다.','',
        '|seed|방법|회차|표본 MSE|잠재 분산|행동 분산|잠재 다봉 비율|행동 다봉 비율|원거리 효과|정책 오차|','|--|--|--:|--:|--:|--:|--:|--:|--:|--:|']
    count=0
    for s in SEEDS:
        for m,path in todo(e,s):
            if not path.exists():continue
            rows=json.loads(path.read_text())['rows']
            assert len(rows)==TASKS[e][2]
            count+=1
            for r in rows:
                lines.append(f'|{s}|{m}|'+''.join((f'{r[a]:.5g}' if a in r else '—')+'|' for a in
                    ['episode','sample_mse','latent_variance','action_variance','latent_peak_fraction','action_peak_fraction','action_shift','action_error']))
    lines.insert(2,f'확인한 정책 {count}/{len(todo(e,42))*3}개.')
    p=out(e)/'diagnostics.md'
    p.with_suffix('.part').write_text('\n'.join(lines)+'\n')
    p.with_suffix('.part').replace(p)
def launch(name,cmd):
    with (LOG/(name+'.log')).open('a') as f:
        return subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
if __name__=='__main__':
    lock=(LOG/'prefix-watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    diag=None
    attempted=set()
    final={}
    counts={}
    while True:
        for e in TASKS:
            n=sum(p.exists() for s in SEEDS for _,p in todo(e,s))
            if n!=counts.get(e):
                diag_table(e)
                counts[e]=n
            if e not in final and not (ROOT/f'reports/E{e}.md').exists() and all(raw(e,s,m,sp).exists() for s in SEEDS for m in methods(e) for sp in SPLITS):
                final[e]=launch(f'prefix-E{e}-finish',['bash',str(P/'prefix_finish.sh'),str(e)])
                note('checking',e)
            if diag and diag.poll() is None:continue
            for s in SEEDS:
                if (e,s) in attempted or all(p.exists() for _,p in todo(e,s)):continue
                if all((modeldir(e,s)/(m+'.json')).exists() for m,_ in todo(e,s)):
                    attempted.add((e,s))
                    diag=launch(f'diag{e}-{s}',['taskset','-c','0-3',sys.executable,'-Bu',str(P/'prefix_diag.py'),str(e),str(s)])
                    note('diagnostic',e,s)
                    break
        if all((ROOT/f'reports/E{e}.md').exists() and counts[e]==len(todo(e,42))*3 for e in TASKS):break
        time.sleep(25)
