"""End-to-end check all ten saved evaluations and first-episode decomposition."""
from spec import *
from report import publish,table
import hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines=['# E01 · Results separating the first episode from overall adaptation','',
       'Training seeds 42–46. Evaluation seed 2026121901. 256 tasks each for ID and OOD. K=20, H=75. The estimator uses one sample at the start of every episode and preserves earlier history. In the first episode there is no interaction record and the initial pose and budget are observed. The correct-answer and independent-goal conditions do not use the estimator.',
       '[All episodes and cumulative values](episodes.md) · [Per-seed differences](paired.csv) · [Code distance](coverage.csv) · [Hashes and replay results](e01_audit.csv) · [Independent review](../logs/results_review.txt)','',
       'In the first episode, sample is the output of the frozen Gaussian, project is that output replaced by the nearest of the 4,096 Teacher codes of the independent training distribution, and fixed is an independent hypothesis. oracle is a diagnostic that uses the true information of the evaluation map. goal encodes only the goal, and raw encodes the goal and hazard coordinates.']
manifest=[]
weights=np.random.default_rng(2026121902).multinomial(N,np.ones(N)/N,10000)/N
for sp in SPLITS:
    reference=None
    lines+=['','## '+sp,'','|Input|First R|First C|First V %|ΣR 20|ΣC 20|Mean C|Cumulative V %|','|---|---:|---:|---:|---:|---:|---:|---:|']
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
    lines+=['','|First-episode contrast|ΔR|ΔC|ΔV %p|Per-seed ΔV %p|','|---|---:|---:|---:|---|']
    for tag in ('goal','raw'):
        for a,b in [('sample','fixed'),('sample','project'),('project','fixed')]:
            d=np.subtract(by[tag+'.'+a],by[tag+'.'+b])[:,:,0,:]
            avg=d.mean(0)
            cells=np.vstack((avg.mean(0),np.quantile(weights@avg,[.025,.975],0))).T
            stats='|'.join(f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]' for v,lo,hi in cells)
            single=', '.join(f'{v:+.2f}' for v in d.mean(1)[:,2])
            lines.append(f'|{tag} · {a} − {b}|{stats}|{single}|')
lines+=['','The 95% interval was obtained by averaging over training seeds and then resampling the same 256 tasks in pairs 10,000 times. The training seeds and the 16 shared noise vectors are fixed. Projection changes both the position of the code and the probability of the hypothesis. The causal effect in later episodes cannot be judged from a mechanical decomposition of the first episode.']
table('e01_audit.csv',manifest)
publish('e01.md','\n'.join(lines))
note('verified',len(manifest),'splits')

