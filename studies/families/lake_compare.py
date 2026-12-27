"""Independent arithmetic check for E210 and compact source-by-estimator comparisons."""
import numpy as np
from lake_replay import source,read
from parity_spec import *

def compare():
    d=out(210)
    lines=['# E210 · 같은 지도에서 학습 이력 변경 전후 비교','',
           '같은 시드의 E190과 E210 차이. 회차별 목표 도달은 1점이다. Cost와 위반 기준은 없다. '
           '발견율은 10회 중 적어도 한 번 성공한 지도 비율이다. 반복 성공 수는 지도별 누적 Return에서 첫 성공을 뺀 값의 전체 지도 평균이다. '
           '3개 학습 시드에서도 같은 평가 지도를 재사용했다.','','[판정](../E210.md) · [회차별](episodes.md) · [대응 구간](contrasts.md)','']
    for s in SEEDS:source(s)
    for sp in splits(210):
        lines+=[f'## {sp}','','|방법|기존 R|공유 R|ΔR|시드별 ΔR (42,43,44)|Cost|위반율|기존 발견율|공유 발견율|기존 반복 성공 수|공유 반복 성공 수|',
                '|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|']
        allr={}
        for m in METHODS:
            for e in ([190,210] if m in METHODS[2:] else [190]):
                values=[]
                for s in SEEDS:
                    with np.load(raw(e,s,m,sp)) as f:
                        assert np.array_equal(f['reward'],f['success']) and f['reward'].shape==(64,10)
                        values.append(f['reward'].sum(1))
                allr[e,m]=np.array(values,dtype=float)
            old=allr[190,m]
            new=allr.get((210,m))
            if new is None:
                lines.append(f'|{m} E190|{old.mean():.4f}|—|—|—|—|—|{(old>0).mean():.2%}|—|{np.maximum(old-1,0).mean():.4f}|—|')
            else:
                delta=new-old
                each=', '.join(f'{x:+.4f}' for x in delta.mean(1))
                lines.append(f'|{m}|{old.mean():.4f}|{new.mean():.4f}|{delta.mean():+.4f}|{each}|—|—|{(old>0).mean():.2%}|{(new>0).mean():.2%}|{np.maximum(old-1,0).mean():.4f}|{np.maximum(new-1,0).mean():.4f}|')
        contrast=np.mean([allr[210,m] for m in METHODS[3:]],0)-allr[210,'Point']
        delta=contrast.mean()
        lo,hi=np.quantile(np.random.default_rng(2026124190).choice(contrast.mean(0),size=(4000,64)).mean(1),[.025,.975])
        lines+=['',f'분포 세 방법 평균 − Point {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]','']
        if (d/'contrasts.md').exists():
            assert f'|{sp}|분포 평균−Point|{delta:+.4f}|' in (d/'contrasts.md').read_text()
            assert f'[{lo:+.4f}, {hi:+.4f}]' in (d/'contrasts.md').read_text()
    (d/'comparison.md').write_text('\n'.join(lines))
if __name__=='__main__':compare()
