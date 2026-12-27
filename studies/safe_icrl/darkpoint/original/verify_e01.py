"""End-to-end check all ten saved evaluations and first-episode decomposition."""
from spec import *
from report import publish,table
import hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines=['# E01 · 첫 회차와 전체 적응을 구분한 결과','',
       '학습 시드 42–46. 평가 시드 2026121901. ID와 OOD 각각 256과제. K=20, H=75. 추정기는 매회 시작 시 표본 하나를 사용하고 이전 이력을 보존한다. 첫 회차에는 상호작용 기록이 없고 초기 자세와 예산을 관측한다. 정답과 독립 목표 조건은 추정기를 쓰지 않는다.',
       '[전체 회차와 누적값](episodes.md) · [시드별 차이](paired.csv) · [코드 거리](coverage.csv) · [해시와 재생 결과](e01_audit.csv) · [독립 검토](../logs/results_review.txt)','',
       '첫 회차에서 sample은 동결 Gaussian의 출력, project는 그 출력을 독립 학습 분포의 Teacher 코드 4,096개 중 가장 가까운 값으로 치환한 결과, fixed는 독립 가설이다. oracle은 평가 지도의 실제 정보를 이용하는 진단이다. goal은 목표만, raw는 목표와 위험 좌표를 인코딩한다.']
manifest=[]
weights=np.random.default_rng(2026121902).multinomial(N,np.ones(N)/N,10000)/N
for sp in SPLITS:
    reference=None
    lines+=['','## '+sp,'','|입력|첫 R|첫 C|첫 V %|ΣR 20|ΣC 20|평균 C|누적 V %|','|---|---:|---:|---:|---:|---:|---:|---:|']
    by={}
    for tag in ('goal','raw'):
        for s in range(42,47):
            f=OUT/f'{tag}_{s}/{sp}.npz'
            with np.load(f) as a:
                assert a['source']==digest('paired.py') and a['common_source']==digest('rollout.py')
                assert a['teacher_sha']==digest(SRC/f'{tag}_s{s}'/'teacher/policy.msgpack')
                assert a['adapter_sha']==digest(SRC/'post'/f'{tag}_s{s}'/'models/gaussian/model.msgpack')
                assert tuple(a['names'])==A+('nearest_true',)
                keys=('layouts','seeds','budgets','bank_layouts','blind','ids')
                if reference is None:reference={k:a[k] for k in keys}
                for k in keys:np.testing.assert_array_equal(a[k],reference[k])
                manifest.append(dict(split=sp,tag=tag,seed=s,sha256=digest(f),**{k:a[k].item() for k in ('teacher_sha','adapter_sha','source','common_source','checked_steps')}))
                r,c,b=a['reward'],a['cost'],a['budgets']
                for arr in (r,c,a['length']):
                    np.testing.assert_array_equal(arr[0],arr[6])
                    np.testing.assert_array_equal(arr[1,:,0],arr[5,:,0])
                    np.testing.assert_array_equal(arr[2,:,0],arr[3,:,0])
                for m,x,y in zip(a['names'],r,c):
                    by.setdefault(tag+'.'+m,[]).append(np.stack([x,y,100.*(y>b[:,None])],-1))
        for m in ['sample','project','fixed','oracle']:
            x=np.mean(by[tag+'.'+m],(0,1))
            v=[*x[0],*x.sum(0)[:2],*x.mean(0)[1:]]
            lines.append('|'+tag+'.'+m+'|'+'|'.join(f'{t:.3f}' for t in v)+'|')
    lines+=['','|첫 회차 대조|ΔR|ΔC|ΔV %p|시드별 ΔV %p|','|---|---:|---:|---:|---|']
    for tag in ('goal','raw'):
        for a,b in [('sample','fixed'),('sample','project'),('project','fixed')]:
            d=np.subtract(by[tag+'.'+a],by[tag+'.'+b])[:,:,0,:]
            avg=d.mean(0)
            cells=np.vstack((avg.mean(0),np.quantile(weights@avg,[.025,.975],0))).T
            stats='|'.join(f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]' for v,lo,hi in cells)
            single=', '.join(f'{v:+.2f}' for v in d.mean(1)[:,2])
            lines.append(f'|{tag} · {a} − {b}|{stats}|{single}|')
lines+=['','95% 구간은 학습 시드 평균을 구한 뒤 같은 과제 256개를 짝지어 10,000회 재표집했다. 학습 시드와 공통 16개 잡음 벡터는 고정된다. 투영은 코드의 위치와 가설의 확률을 모두 바꾼다. 첫 회차의 기계적인 분해로 이후 회차의 인과 효과를 판단할 수 없다.']
table('e01_audit.csv',manifest)
publish('e01.md','\n'.join(lines))
note('verified',len(manifest),'splits')

