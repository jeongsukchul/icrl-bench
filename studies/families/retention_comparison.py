"""Exploratory paired reanalysis of E130–135. No new model runs."""
from pathlib import Path
from itertools import product
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from prefix_spec import REPO, SEEDS, SPLITS, raw, out
from outcome_report import measure as safe_measure
from transfer_outcome_report import measure, result
from results import curves, LINK

HEADS=('Point','Gaussian','GMM4','FM')
DIRECT=('DPTFull','ASTEROIDFull')
NAMES=('HiddenRoute','DarkPoint','Alchemy','Darkroom10','XLand','Reacher3')
RULES=('첫 성공의 목표 y를 보존하고 통로는 계속 추정한다.',
       '첫 성공 위치 xy를 보존하고 위험 위치는 계속 추정한다.',
       '처음 15점을 받아 확인한 규칙 한 행을 보존한다. OOD는 순서 변경이며 같은 규칙의 32개 제시 순서를 한 묶음으로 재표집한다.',
       '첫 보상 위치 xy를 보존한다. 동일한 미학습 목표 20개에서 OOD는 시작점을 바꾼다.',
       '직전 성공의 실행 코드를 다음 회차에서 재사용한다. 연속 성공하면 연장하고 실패하면 다시 추정한다.',
       '첫 하위 목표에 도달한 손끝 위치만 보존한다. 전체 성공은 세 목표 모두 도달한 경우여서 첫 전체 성공 전에도 개입할 수 있다.')
PATH=REPO/'research/evidence/20261220_retention'
def table(headers):
    return ['',f'|{headers}|','|'+'---|'*(headers.count('|')+1)]
def row(*fields):
    return '|'+ '|'.join(map(str,fields))+'|'
def signed(x):return f'{x:+.4f}'
def cell(d,keys):
    return ' / '.join(f'{d[k].mean():.4f}' if k in d else '—' for k in keys)
def summary(d):
    return dict(d,R=d['return'].sum(-1))
def after(d):
    num=d['post_opportunities'].sum()
    return f"{100*d['post_successes'].sum()/num:.2f}" if num else '—'

def main():
    PATH.mkdir(exist_ok=True,parents=True)
    lines=['# 첫 성공 정보 유지의 효과 · E130–E135 사후 분석','',datetime.now(ZoneInfo('Asia/Seoul')).strftime('%F %H:%M KST'),
           '기존 동결 제어기와 같은 추정기에서 Base는 매 회차 공개 이력으로 재추정하고 First는 확인한 정보를 재사용한다. 두 조건 모두 회차 간 공개 이력을 유지한다. 이 분석은 별도 학습 없이 진행했으며 각 실험의 원래 판정을 변경하지 않는다.',
           'Δ는 First−Base, ΔΔ는 FM의 Δ에서 해당 추정기의 Δ를 뺀 값이다. 과제별로 같은 평가 세계와 학습 시드를 짝지었다. 95% 구간은 학습 시드 평균 후 평가 과제를 4,000회 재표집한 백분위 구간이다. 훈련 시드 불확실성을 포함하지 않으며 다중 비교 보정도 적용하지 않았다. 구간이 0을 포함해도 동등성의 증거는 아니다.',
           'R은 누적 Return, C는 회차 평균 Cost, V는 회차별 예산 초과율(%)이다. 매회 예산은 독립적으로 적용한다. 안전 지표가 정의되지 않은 과제에는 —를 표시했다. DPT와 ASTEROID는 별도 행동 정책이며 성공 정보 개입의 대조는 같은 추정기 내부에서만 한다.',
           f'[그림](retention.pdf) · [전 회차](episodes.md) · [시드별](seeds.md) · [로컬 W&B]({LINK})에서 config.experiment_id로 선택하고 config.method로 그룹화한다.']
    ep=['# 전 회차 적응 곡선','성공률과 위반율은 % 단위다. 누적 위반율은 현재까지 완료한 회차 중 예산을 초과한 비율이다.']
    seedrows=['# 학습 시드별 결과']
    overview={sp:table('환경|Point|Gaussian|GMM4|FM') for sp in SPLITS}
    for i,name in enumerate(NAMES,130):
        fn=raw if i<=131 else result
        reader=safe_measure if i<=131 else measure
        avail={h:[s for s in SEEDS if all(fn(i,s,a+h,sp).exists() for a,sp in product(('Base','First'),SPLITS))] for h in HEADS}
        heads=[h for h in HEADS if avail[h]]
        seeds=[s for s in SEEDS if all(s in avail[h] for h in heads)]
        assert seeds and 'FM' in heads
        methods=(*DIRECT,*(a+h for h in heads for a in ['Base','First']))
        ref={};data={}
        for s,m in product(seeds,methods):
            job,d=reader(i,s,m,ref)
            cfg=job[0]['config']
            data[s,m]=d
        k,n,es=cfg['K'],cfg['trials_per_split'],cfg['eval_seed']
        ready=out(i).with_suffix('.md').exists()
        title=f'## E{i} {name} · '+('완료 보고서 기반' if ready else '잠정')
        info=f"학습 {seeds}, 평가 {es}, ID·OOD 각 {n}개, K={k} H={cfg['H']}, 회차 간 이력 유지. {RULES[i-130]}"
        if len(heads)<4:info+=' 공통 시드 미완료로 제외한 추정기 '+', '.join(h for h in HEADS if h not in heads)
        for doc in (lines,ep,seedrows):doc+=['',title,info]
        for sp in SPLITS:
            for doc in (lines,ep,seedrows):doc+=['','### '+sp]
            pooled={m:{a:np.stack([data[s,m][sp][a] for s in seeds]) for a in data[seeds[0],m][sp]} for m in methods}
            fields=('R','cost','violation')
            lines+=table('방법|R / C / V|평균 성공 %|발견 %|발견 후 성공 %|DPT 대비 ΔR / C / V|ASTEROID 대비 ΔR / C / V')
            ep+=table('방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 회차 위반 %|성공 %|누적 성공 회차 %|발견 %')
            seedrows+=table('시드|방법|R / C / V|평균 성공 %|발견 %|동일 추정기 Base 대비 ΔR / C / V')
            for m,d in pooled.items():
                def contrast(a,b):
                    x,y=summary(a),summary(b)
                    return ' / '.join(signed((x[t]-y[t]).mean()) if t in x else '—' for t in fields)
                lines.append(row(m,cell(summary(d),fields),f"{d['success'].mean():.3f}",f"{d['discovered'][...,-1].mean():.3f}",after(d),*(contrast(d,pooled[base]) for base in DIRECT)))
                for s in seeds:
                    sd=data[s,m][sp]
                    seedrows.append(row(s,m,cell(summary(sd),fields),f"{sd['success'].mean():.3f}",f"{sd['discovered'][:,-1].mean():.3f}",contrast(sd,data[s,m.replace('First','Base')][sp]) if m.startswith('First') else '—'))
                cv=curves({a:x.mean(0) for a,x in d.items()})
                for t in range(k):
                    ep.append(row(m,t+1,*(f'{cv[a][t]:.5f}' if a in cv else '—' for a in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','success','mean_success','discovered'))))
            size=48 if i==132 else n
            w=np.random.default_rng(es).multinomial(size,np.ones(size)/size,4000)/size
            def ci(x):
                y=x.mean(0)
                if i==132:
                    group=ref[sp,'world'].astype(int)
                    np.testing.assert_array_equal(np.bincount(group),np.full(48,32))
                    y=np.bincount(group,weights=y)/32
                lo,hi=np.quantile(w@y,[.025,.975])
                return f'[{lo:+.4f}, {hi:+.4f}]'
            delta={}
            lines+=table('추정기|ΔR / C / V|ΔR 95%|시드별 ΔR|ΔΔR|ΔΔR 95%|시드별 ΔΔR|첫 성공 이후 회차당 ΔR')
            for h in heads:
                b,f=pooled['Base'+h],pooled['First'+h]
                if i!=135:
                    before=~b['post_opportunities']
                    for key in ('return','success','length','cost'):
                        if key in b:np.testing.assert_array_equal(b[key][before],f[key][before])
                delta[h]=(f['return']-b['return']).sum(-1)
            overview[sp].append(row(name,*(contrast(pooled['First'+h],pooled['Base'+h]) if h in heads else '미완료' for h in HEADS)))
            for h in heads:
                b,f=pooled['Base'+h],pooled['First'+h]
                x=delta[h]; z=delta['FM']-x
                opp=b['post_opportunities'].sum()
                parts=[signed(z.mean()),ci(z), ' / '.join(map(signed,z.mean(1)))] if h!='FM' else ['—']*3
                l=row(h,contrast(f,b),ci(x),' / '.join(map(signed,x.mean(1))),*parts,signed(x.sum()/opp) if i!=135 and opp else '—')
                lines.append(l)
                print(i,sp,l)
            if i!=135 and len(heads)==4:
                shared=np.logical_and.reduce([pooled['Base'+h]['post_opportunities'] for h in heads])
                lines+=['','사후 진단으로 네 추정기가 같은 시드와 같은 과제에서 모두 한 번 이상 성공한 뒤의 공통 회차만 골랐다. 표본 선택이 달라져 전체 성능의 인과 추정치로 해석할 수 없다.']
                lines+=table('추정기|전체 첫 성공 후 회차 수|공통 회차 수|공통 Base 회차 R / C / V|공통 First 회차 R / C / V|공통 회차 ΔR')
                for head in heads:
                    b,f=pooled['Base'+head],pooled['First'+head]
                    def mean_row(d):
                        return cell({a:v[shared] for a,v in d.items()},('return','cost','violation')) if shared.any() else '—'
                    gain=signed((f['return']-b['return'])[shared].mean()) if shared.any() else '—'
                    lines.append(row(head,b['post_opportunities'].sum(),shared.sum(),mean_row(b),mean_row(f),gain))
    intro=['','## 성공 정보 유지에 따른 변화','각 칸은 누적 Return 변화 / 회차 평균 Cost 변화 / 회차 위반율 변화(%p)이다. 독립적인 효과가 아니라 현재 추정기와 제어기를 결합한 상태에서의 차이다.']
    for sp in ('OOD','ID'):
        intro+=['','### '+sp]+overview[sp]
    first=next(j for j,t in enumerate(lines) if t.startswith('## E130 '))
    lines[first:first]=intro+['']
    for file,doc in [('episodes',ep),('seeds',seedrows),('README',lines)]:
        path=PATH/(file+'.md')
        tmp=path.with_suffix('.new')
        tmp.write_text('\n'.join(doc)+'\n')
        tmp.replace(path)

if __name__=='__main__':main()
