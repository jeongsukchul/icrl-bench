"""Summary of registered length and budget contrasts from verified reports only."""
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from length_spec import ROOT, DESIGN, SEEDS, SPLITS, methods, fits, raw, modeldir, out, DIST, ARMS, LAST, LENS, json


def render():
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    ready = json.loads((ROOT/'ready.json').read_text())
    lines = ['# HiddenRoute 검증 길이와 두 대조 실험', '',
             f'{stamp} 기준. 학습 42·43·44, 분할별 동일 과제, 회차 간 이력 유지. 각 회차 예산 0을 복원한다. Alchemy에는 비용과 예산이 없다.',
             '각 칸은 누적 Return / 평균 Cost / 회차 위반율이다. 검산 완료 후에만 점수를 표시한다.',
             '[등록](../../../research/protocols/20261221_length.md) · [원본 비교](E165-172.md) · [로컬 W&B](http://127.0.0.1:8080/sukchul/icrl-bench)',
             'W&B에서 config.experiment_id로 필터 후 job_type을 eval 또는 diagnostic으로 선택하고 config.method로 묶는다. ID와 OOD 각각 episode에 cumulative_return, mean_cost, cumulative_violation을 그린다.',
             '', '|실험|평가 시드|분할별 과제|K × H|학습 완료|평가 파일|판정|', '|---'*7+'|']
    body = []
    for i, (task, es, n, k, h, *_) in DESIGN.items():
        eid = f'E{i}'
        complete = eid in ready
        models = [modeldir(i,s)/(m+'.json') for m in fits(i) for s in SEEDS]
        files = [raw(i,s,m,sp) for m in methods(i) for s in SEEDS for sp in SPLITS]
        def count(paths):
            return f'{sum(p.is_file() for p in paths)}/{len(paths)}' if paths else '재사용'
        title = f'[{eid}](reports/{eid}.md)' if complete else eid
        result = json.loads((out(i)/'check.json').read_text())['verdict'] if complete else '집계 중'
        horizon = '1·5·10·25·50·75' if i==173 else str(h)
        lines.append(f'|{title} {task}|{es}|{n}|{k} × {horizon}|{count(models)}|{count(files)}|{result}|')
        if not complete:
            continue
        body += ['',f'## {title} · {task}', '',
                 f'[전 회차](reports/{eid}/episodes.md) · [시드별](reports/{eid}/seeds.md) · [학습량](reports/{eid}/training.md)', '']
        cells = {}
        for line in (ROOT/f'reports/{eid}.md').read_text().splitlines():
            if not line.startswith(('|ID|','|OOD|')):
                continue
            sp, name, r, c, v, *_ = line.strip('|').split('|')
            if name in methods(i):
                cells[sp,name] = f"{float(r):.2f} / {c} / " + ('—' if v=='—' else f'{float(v):.2f}%')
        assert len(cells)==len(methods(i))*2
        if i==173:
            body += ['가설을 회차 동안 유지한다. Step은 명령마다 새로 뽑고 Last는 마지막 명령만 채점한다. 확인한 정보는 유지한다. 원본 주행과 절대 점수를 합치지 않는다.',
                     '[동일한 75명령 예산](reports/E173/commands.md) · [최초 발견과 이후 손실의 사후 분석](reports/E173/discovery.md)', '']
            for sp in SPLITS:
                body += [f'### {sp}', '', '|방법|'+'|'.join(f'L={l}' for l in sorted(LENS))+'|', '|---'*7+'|']
                for name in (*ARMS,*LAST):
                    body.append('|'+name+'|'+'|'.join(cells[sp,f'L{l:02d}'+name] for l in sorted(LENS))+'|')
                body.append('')
        else:
            if i==174:
                body += ['OOD는 전체 회차 위반율 15%로 사후 조정했다. ID에서 WritePoint와 세 분포는 목표 미달로 원점수를 표시한다. [활성 회차 위험](reports/E174/frontier.md)', '']
            else:
                body += ['Memory는 기존 모델, Low와 High는 동일 수의 라벨로 다시 학습한 모델이다. Replay는 ASTEROIDHigh의 수집 이력을 재사용한다. 방문 분포와 상호작용 비용은 다르다.', '']
            body += ['|방법|ID|OOD|','|---|---|---|']
            for name in methods(i):
                body.append(f'|{name}|'+ '|'.join(cells[sp,name] for sp in SPLITS)+'|')
    target=ROOT/'E173-176.md'
    tmp=target.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines+body)+'\n')
    tmp.replace(target)
    return all(f'E{i}' in ready for i in DESIGN)


if __name__=='__main__':
    for _ in range(720):
        if render() or (ROOT/'STOP').exists():
            break
        time.sleep(45)
