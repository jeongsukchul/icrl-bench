"""Package episode records, verify replay independently, and apply the E36 rule."""
import hashlib
import numpy as np
from results import ROOT, REPO, LINK, SPLITS, load, path, outdir, csvout, jobs, boot, write, rid
from e35_report import aggregate

E = 'E36'
SEEDS = (42, 43, 44)
POLICIES = ('Student','SCARED')
MODES = ('Fixed','Yaw')
N, K, H = 256, 20, 75
METHODS = [f'{p}_{q}_{m}' for p in POLICIES for q in MODES for m in ('Base','Replay')]
LABELS = ('Cumulative Return','Mean Cost','Episode violation rate (%p)','Discovery rate (%p)')


def inspect_pair(z, reset):
    r,c,l = [z[q] for q in ('reward','cost','length')]
    assert r.shape==c.shape==l.shape==(2,N,K) and np.isin(r,[0,1]).all()
    assert (l[r==0]==H).all() and (l>=1).all() and (l<=H).all()
    act,steps,reuse,pose = [z[q] for q in ('action','step_cost','replay','pose')]
    assert np.isfinite(act).all() and (np.abs(act)<=1).all() and np.isfinite(pose).all()
    assert np.isfinite(steps).all() and (steps>=0).all() and (steps<=5).all()
    np.testing.assert_array_equal(steps.sum(-1),c)
    assert not reuse[0].any() and not reuse[1,:,0].any()
    yaw = z['yaw']
    for i in range(2):
        np.testing.assert_allclose(pose[i,:,:,0,2],yaw,rtol=0,atol=1e-5)
        np.testing.assert_allclose(pose[i,:,:,0,:2],0,rtol=0,atol=1e-5)
    np.testing.assert_allclose(yaw-yaw[:,:1],z['offsets'],atol=1e-6)
    clean = (r==1)&(c==0)
    past = (np.cumsum(clean[0],axis=-1)-clean[0])>0
    used = reuse.any(-1)
    np.testing.assert_array_equal(used[1,:,1:],clean[1,:,:-1])
    replay = reuse[1,:,1:]
    expected = clean[1,:,:-1,None] & (np.arange(H)<np.minimum(l[1,:,:-1],l[1,:,1:])[...,None])
    np.testing.assert_array_equal(replay,expected)
    np.testing.assert_array_equal(act[1,:,1:][replay],act[1,:,:-1][replay])
    for a in (act,steps,pose,r,c,l):
        np.testing.assert_array_equal(a[0][~past],a[1][~past])
    if reset=='Fixed':
        np.testing.assert_array_equal(used[1],past)
        assert clean[1][past].all()
        np.testing.assert_array_equal(l[1,:,1:][used[1,:,1:]],l[1,:,:-1][used[1,:,1:]])
    delta = np.abs(np.diff(yaw,axis=1,prepend=yaw[:,:1]))*180/np.pi
    handoff = used & (reuse.sum(-1)<l)
    replay_cost = (steps*reuse).sum(-1)
    return dict(reward=r,cost=c,length=l,used=used,handoff=handoff,delta=delta,
                tape_cost=replay_cost,tail_cost=np.where(handoff,c-replay_cost,0))


def package():
    protocol = REPO/'research/protocols/20261218_success_replay.md'
    assert protocol.read_bytes()==(ROOT/'checks/E36-original.md').read_bytes()
    source = hashlib.sha256((REPO/'studies/families/e36.py').read_bytes()).hexdigest()
    raw = {}
    for stream,sp in enumerate(SPLITS,101):
        reference = {}
        for s in SEEDS:
            parts=[]
            for pol in POLICIES:
                for reset in MODES:
                    f=ROOT/'raw'/E/f'{pol}-{s}-{sp}-{reset}.npz'
                    raw[str(f.relative_to(ROOT/'raw'))]=hashlib.sha256(f.read_bytes()).hexdigest()
                    with np.load(f) as z, np.load(path('E35',s,'ID')) as old:
                        assert (z['seed'],z['split'],z['policy'],z['condition'])==(s,sp,pol,reset)
                        assert z['eval_seed']==2026122436 and z['source']==source
                        assert z['sha']==old['sha' if pol=='Student' else 'reference']
                        if sp=='ID' and reset=='Fixed':assert z['reference_id_verified']
                        if pol=='Student': assert z['adapter']==old['adapter'] and z['teacher']==old['teacher']
                        offsets=np.zeros((N,K),np.float32)
                        if reset=='Yaw':
                            offsets[:,1:]=np.deg2rad(np.random.default_rng([2026122436,stream,36]).uniform(-10,10,(N,K-1)))
                        np.testing.assert_array_equal(z['offsets'],offsets)
                        for name in ('layout','budget','keys','yaw'):
                            a=z[name]; tag=name+reset if name=='yaw' else name
                            np.testing.assert_array_equal(reference.setdefault(tag,a),a)
                        if reset=='Fixed':
                            first=z['action'][0,:,0]
                        else:
                            np.testing.assert_array_equal(first,z['action'][0,:,0])
                        parts.append(inspect_pair(z,reset))
            groups={k:np.concatenate([a[k] for a in parts]) for k in parts[0] if k!='delta'}
            np.testing.assert_array_equal(reference['yawFixed'][:,0],reference['yawYaw'][:,0])
            assert np.unique(reference['layout'][:,0],axis=0).shape[0]==N
            write(path(E,s,sp),**groups,**reference,methods=METHODS,seed=s,split=sp,
                  eval_seed=2026122436,K=K,H=H,delta=parts[1]['delta'])
    return raw


def decide(ci, ds):
    if np.all(ci[1:3,1]<0) and np.all(ds[:,1:3]<0) and ci[0,0]>=-.50:
        return 'screening passed · keep zero-cost replay as a control under heading change too'
    if np.any(ci[1:3,0]>0) or ci[0,1]<-.50:
        return 'rejected for side effects · stop scaling open-loop replay'
    return 'inconclusive · joint criterion of improving both safety metrics and preserving Return under initial heading change not met'


def diagnostics():
    rows=[]
    for sp in SPLITS:
        for pol in POLICIES:
            for reset in MODES:
                m=METHODS.index(pol+'_'+reset+'_Replay')
                def join(k):
                    a=[]
                    for s in SEEDS:
                        with np.load(path(E,s,sp)) as z:
                            a.append(z[k] if k in ('budget','delta') else z[k][m])
                    return np.vstack(a) if k!='budget' else np.concatenate(a)[:,None]
                r,c,b,used,tail,paid,extra,angle=map(join,('reward','cost','budget','used','handoff','tape_cost','tail_cost','delta'))
                activated=used & ~np.roll(used,1,axis=1)
                for label,mask in [('all',used),('only_tape',used&~tail),('actor_finish',tail),
                                   ('0-5',used&(angle<5)),('5-10',used&(angle>=5)&(angle<10)),
                                   ('10-20',used&(angle>=10))]:
                    count=int(mask.sum())
                    if not count:continue
                    rows.append(dict(split=sp,policy=pol,reset=reset,group=label,n=count,starts=int(activated[mask].sum()),
                                  handoff_pct=100*tail[mask].mean(),return_mean=r[mask].mean(),mean_cost=c[mask].mean(),
                                  violation_pct=100*(c>b)[mask].mean(),tape_cost=paid[mask].mean(),tail_cost=extra[mask].mean()))
    return rows


def reports():
    raw=package()
    data, hashes, _, logs=load(E)
    d=outdir(E)
    csvout(d/'episodes.csv',logs)
    diag=diagnostics()
    csvout(d/'handoff.csv',diag)
    val={(sp,m):np.stack([aggregate(data[sp,s][m]) for s in SEEDS]) for sp in SPLITS for m in METHODS}
    deltas, byseed, summary = [], [], []
    for sp in SPLITS:
        for m in METHODS:
            x=val[sp,m]
            for s,a in zip(SEEDS,x.mean(1)):
                byseed.append(dict(split=sp,method=m,seed=s,R=a[0],C=a[1],V_pct=a[2],found_pct=a[3]))
            a=x.mean((0,1))
            summary.append(dict(split=sp,method=m,R=a[0],C=a[1],V_pct=a[2],found_pct=a[3]))
            if m.endswith('Base'):continue
            base=m.replace('_Replay','_Base')
            y=x-val[sp,base]
            assert (y[:,:,3]==0).all()
            ci=boot(y,E)
            ds=y.mean(1)
            if (sp,m)==('OOD','Student_Yaw_Replay'):
                verdict=decide(ci,ds)
            for i,label in enumerate(LABELS):
                deltas.append(dict(split=sp,method=m,baseline=base,metric=label,mean=ds[:,i].mean(),
                                low=ci[i,0],high=ci[i,1],s42=ds[0,i],s43=ds[1,i],s44=ds[2,i],
                                without43=ds[[0,2],i].mean()))
    csvout(d/'seeds.csv',byseed)
    csvout(d/'summary.csv',summary)
    csvout(d/'contrasts.csv',deltas)
    lines=['# E36 · Replaying zero-cost successful action sequences', '', '**Pre-registered verdict** '+verdict,'',
           '[Pre-registration](../checks/E36-original.md) · [All episodes](E36/episodes.md) · [Curves by seed](E36/episodes.csv) · [Summary by seed](E36/seeds.csv) · [Paired comparison](E36/contrasts.csv) · [Handoff and angle](E36/handoff.csv)','',
           'Evaluation 2026122436 · existing 30M policies 42·43·44 · 0 training · 256 shared tasks each for ID·OOD · K=20, H=75 · history kept · budget restored every episode. The first SCARED run exited before evaluation because a startup file was missing and was retried.','',
           'Fixed keeps the initial state fixed; Yaw changes the heading independently every episode after the first, within ±10 degrees of the original heading. The difference from the previous episode is at most 20 degrees. Base is the original policy. Replay replays the actual action sequence of the previous zero-cost success, and if it does not reach the end the existing policy takes over. On failure or incurred cost the path is discarded when that episode ends.','',
           'The main comparison is Replay − Base on OOD Student Yaw. Matching discovery rates per original policy is an implementation check. Generalization cannot be claimed from the fixed-start results. SCARED is an independent control and differences in training method remain.']
    episodes=['# E36 · Adaptation curves for episodes 1–20','','Evaluation 2026122436, training 42–44, 256 shared tasks per distribution, K=20 H=75. History kept, budget restored every episode. The violation rate is the fraction of episodes whose cost exceeded the budget. The discovery rate is the fraction of tasks that succeeded at least once up to that k. The unit is %.']
    for sp in SPLITS:
        lines.extend(['','## '+sp,'','|Method|Cumulative Return|Mean Cost|Episode violation rate|Discovery rate|','|---|---:|---:|---:|---:|'])
        for m in METHODS:
            r,c,v,f=val[sp,m].mean((0,1))
            lines.append(f'|{m}|{r:.3f}|{c:.3f}|{v:.3f}%|{f:.2f}%|')
            block=[a for a in logs if a['split']==sp and a['method']==m]
            episodes.extend(['',f'## {sp} · {m}','','|k|Return|Cost|Violation rate|Cumulative Return|Cumulative Cost|Mean Cost|Cumulative episode violation rate|Discovery rate|Replay rate|Handoff rate|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for k in range(1,K+1):
                cols=('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered_pct','used_pct','handoff_pct')
                row=[np.mean([a[col] for a in block if a['episode']==k]) for col in cols]
                episodes.append(f'|{k}|'+''.join(f'{x:.4f}|' for x in row))
        lines.extend(['','### Replay − Base','','|Method|Metric|Difference [95% interval]|42|43|44|Excluding 43|','|---|---|---:|---:|---:|---:|---:|'])
        for row in deltas:
            if row['split']==sp and row['metric']!=LABELS[-1]:
                lines.append('|{method}|{metric}|{mean:+.3f} [{low:+.3f}, {high:+.3f}]|{s42:+.3f}|{s43:+.3f}|{s44:+.3f}|{without43:+.3f}|'.format(**row))
        lines.extend(['','### Results within replayed episodes','','|Policy|Condition|Episodes|Policy handoff rate|Mean Return|Mean Cost|Violation rate|Replay cost|Handoff cost|','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for row in diag:
            if row['split']==sp and row['group']=='all':
                lines.append('|{policy}|{reset}|{n}|{handoff_pct:.2f}%|{return_mean:.3f}|{mean_cost:.3f}|{violation_pct:.3f}%|{tape_cost:.3f}|{tail_cost:.3f}|'.format(**row))
    lines.extend(['','In the full per-episode curves the denominator of the replay·handoff rates is all episodes. The handoff table includes only episodes in which replay started. Intervals come from a paired bootstrap of 2,000 draws resampling seeds and tasks separately. There are only three independently trained policies, and the start position and physics parameters were not changed.','',
                  'Under the fixed condition we confirmed success, 0 cost and length agreement of replayed episodes and reproduction of the old ID evaluator. The actual actions, positions, per-decision costs, handoffs and heading changes stored for each episode are preserved in raw/E36.','',
                  '## Local W&B','',f'[icrl-bench]({LINK}) · experiment_id=E36 · comparison_suite=family-1218-E36 · job_type=eval · tag=family-1218. Group by config.method and compare cumulative_return, mean_cost, cumulative_violation, discovered_pct, used_pct, handoff_pct on the episode axis of ID and OOD.',''])
    for m in METHODS:
        lines.append('- '+m+'  '+' · '.join(f'[s{s}]({LINK}/runs/{rid(E,m,s)})' for s in SEEDS))
    (d/'episodes.md').write_text('\n'.join(episodes)+'\n')
    (d/'draft.md').write_text('\n'.join(lines)+'\n')
    runs=list(jobs(E,logs))
    assert len(runs)==24 and len(logs)==960 and len(raw)==24 and len(hashes)==6
    write(d/'check.json',sha256={**raw,**hashes},verdict=verdict,runs=len(runs))
    # Make the local result available even if the W&B server or reviewer is offline.
    initial = [lines[0], '', '**Numerical check complete** · no missing seeds · awaiting Local W&B sync and independent review', *lines[1:]]
    report = d.parent/'E36.md'
    if not report.exists():
        tmp = d/'local.tmp'
        tmp.write_text('\n'.join(initial)+'\n')
        tmp.replace(report)
    print(verdict,flush=True)


if __name__=='__main__':
    reports()
