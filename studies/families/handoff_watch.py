"""Bounded local queue for E233. Preserve existing work and never interrupt other jobs."""
import subprocess, time, fcntl, sys, shutil, os, traceback
from seed_handoff import D, ROOT, REPO, guard, log, digest

P=REPO/'studies/families'
def progress():
    return (len(list((ROOT/'raw').glob('E220-*.npz'))),len(list((ROOT/'raw').glob('E233-*Plus*.npz'))))

def poll():
    guard()
    if (ROOT/'reports/E233.md').is_file():return
    last=None
    log('E233 대기 · 기존 E220 우선. 빈 로컬 V100 한 장만 허용. B4500은 사용하지 않는다.')
    while progress()[1]<36:
        guard()
        count,_=progress()
        if count!=last:
            log(f'E220 Room40 {count}/216개 저장 · 검산 전')
            last=count
        line=next((s for s in (ROOT/'reports/CROSS_STATUS.md').read_text().splitlines() if s.startswith('|E220 ')),None)
        if count==216 or (line and line.endswith('|0|') and line.split('|')[4]==''):
            if shutil.disk_usage(ROOT).free < 5*2**30:raise RuntimeError('storage')
            inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,name','--format=csv,noheader,nounits'],text=True)
            for row in inventory.splitlines():
                i,used,name=map(str.strip,row.split(','))
                if i not in ('0','1','2','4','5','6','7') or 'V100' not in name or int(used)>=128:continue
                if subprocess.check_output(['nvidia-smi','-i',i,'--query-compute-apps=pid','--format=csv,noheader']).strip():continue
                guard()
                log('E233 V100 '+i+' 유휴 확인 · 소유·잠금 재확인 후 재생 검사')
                r=subprocess.Popen(['bash',str(P/'commit_gpu.sh'),i,'E233-1','seed_handoff.py'])
                while r.poll() is None:
                    time.sleep(8)
                    count,_=progress()
                    if count!=last:log(f'E220 Room40 {count}/216개 저장 · 검산 전');last=count
                if r.returncode==8:guard();continue
                if r.returncode!=0:raise RuntimeError('E233 worker failed, see logs/E233-watch.log')
                assert progress()[1]==36
                break
        time.sleep(12)
    guard()
    log('E233 신규 평가 저장 완료 · 모든 대조군 검산 및 판정 시작')
    subprocess.run([sys.executable,str(P/'handoff_report.py'),'finish'],check=True)
    log('E233 보고서 발행 완료 · 추가 학습 자동 확장 없음')
if __name__=='__main__':
    with (D/'watch.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:poll()
        except SystemExit as exc:
            log('E233 일시 중지 · 중지 표시 또는 기존 실행 조건 확인 필요')
            raise
        except Exception:
            log('E233 중단 · 검산 또는 실행 오류. logs/E233-watch.log에 상세 기록')
            raise
