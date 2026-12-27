"""E326: pair decisions on E325's original collector maps, without resimulation."""
import fcntl
import itertools
import math
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import matched_options as src
from prefix_spec import REPO, ROOT, SEEDS, SPLITS, digest, out, raw, write
from shape_publish import package, report

D = out(326)
E = 'E326'
PLAN = REPO / 'research/protocols/20261222_original_maps.md'
ARMS = ('Replay', 'PairedMulti', 'PairedPoint')
DON = src.DON
FILES = [ROOT / 'raw' / f'E326-{sp}.npz' for sp in SPLITS]
RULES = src.RULES.split('[ground-truth reference] The actual evaluation')[0].replace('[heuristic] Uniform is uniform over the 8. ', '') + (
    '[heuristic] Replay keeps the first-success path. [ground-truth reference] The collection maps and goals are used only for scoring and verification.')
eq = np.testing.assert_array_equal


def manifest():
    files = [PLAN, Path(__file__), Path(src.__file__), src.D/'check.json', src.D/'episodes.md',
             Path(__file__).with_name('shape_publish.py')]
    hashes = src.read(src.D/'check.json')['sha256']
    assert len(hashes) == 17 and hashes == {p.name: digest(p) for p in src.paths()}
    return dict(experiment_id=E, comparison_suite='original_maps', comparison_variable='goal_representation',
                baseline=['Replay','PairedPoint'], methods=[d+'-'+a for d in DON for a in ARMS],
                seeds=list(SEEDS), attempts=1, training_budget='0, frozen E80 via E325', eval_seed=src.ES,
                evaluation_protocol='E325 collector maps K20 H75 ID/OOD 256, first successful path only',
                primary='OOD paired loss and rescue with sparse event check', tags=[E,'icrl-comparison','original-maps'],
                template='paired diagnostic and original collector links', trigger='both splits checked',
                inputs=hashes, files={str(f.relative_to(REPO)):digest(f) for f in files})


def guard():
    if src.paused(D) or src.paused(ROOT.parent/'transfer_interventions_1217'):
        raise SystemExit(8)


def select(fit, tape, budget):
    # No world or test arrays are passed to either selector.
    _,multi,point,_ = src.choices(fit, tape[None], budget)
    pair = np.stack([multi[0], point[0]])
    t = fit['fittape'].astype(int)
    gap = np.abs(t.sum(1)-tape.sum())
    order = np.lexsort((np.arange(512),np.abs(t-tape).sum(1),gap))[:32]
    check = np.zeros((2,8))
    for k, tag in enumerate(('fit','mean')):
        reach = fit[tag+'hit'][:,1:]
        score = ((fit[tag+'cost'][:,1:] <= budget) & reach)[order].sum(0)
        score[reach.sum(0)*10 < 9*len(reach)] = 0
        if score.max():
            ties = score == score.max()
            check[k] = ties / ties.sum()
    if not check.any(1).all():
        check.fill(0)
    eq(pair,check)
    return pair


def evaluate(xy,world,tape):
    # First arrival inclusive, five physics ticks per action. Cross-check by distances.
    x = xy.astype(np.float64)
    inside = np.square(x-world[0]).sum(-1) <= .09
    end = np.where(inside.any(1),inside.argmax(1)+1,375)
    contact = (np.square(x[:,:,None]-world[None,None,1:]).sum(-1)<.04).any(-1)
    contact &= np.arange(375)<end[:,None]
    eq(contact[0].reshape(75,5).sum(1),tape)
    assert inside[0].any()
    dist = cdist(x.reshape(-1,2), world).reshape(9,375,9)
    for k,row in enumerate(dist):
        arrived = np.flatnonzero(row[:,0]<=.30)
        stop = arrived[0]+1 if len(arrived) else 375
        assert bool(len(arrived)) == bool(inside[k].any()) and stop == end[k]
        eq(row[:stop,1:].min(1)<.20,contact[k,:stop])
    return inside.any(1),contact.sum(1)


def split(sid):
    guard()
    sp = SPLITS[sid]
    with np.load(src.dst(sp)) as a:
        xy,ep,tape,b = a['xy'],a['episode'],a['trace'][...,31],a['budget']
    with np.load(raw(325,42,DON[0],sp)) as z:
        w = z['world']
    assert len(np.unique(w[:,0],axis=0)) == 256
    shape = (3,2,256)
    p = np.zeros((*shape,2,8))
    hit = np.zeros((*shape,9),bool)
    cost = np.full((*shape,9),-1,int)
    eligible = np.zeros(shape,bool)
    for h,s in enumerate(SEEDS):
        guard()
        with np.load(src.dst(s)) as a:
            fit = {k:a[k][sid] for k in a.files if k.startswith(('fit','mean','valid'))}
        for j,m in enumerate(DON):
            with np.load(raw(325,s,m,sp)) as a:
                eq(a['world'],w)
                eq(a['budget'],b)
                won = a['reward'][:,:19]>0
                first = won.argmax(1)
                eq(ep[h,:,j],np.where(won.any(1),first+1,0))
                obs = tape[h,:,j].astype(int)
                eq(obs,a['tok'][np.arange(256),first,:,31])
                eq(obs.sum(1),a['cost'][np.arange(256),first])
            eligible[h,j] = won.any(1) & (obs.sum(1)>b)
            for i in np.flatnonzero(eligible[h,j]):
                if fit['valid'][i,j]:
                    p[h,j,i] = select({k:v[i,j] for k,v in fit.items()},obs[i],b[i])
                hit[h,j,i],cost[h,j,i] = evaluate(xy[h,i,j],w[i],obs[i])
    assert eligible.sum()==(162,67)[sid]
    write(FILES[sid],eligible=eligible,p=p,hit=hit,cost=cost,budget=b,
          split=sp,manifest=digest(D/'manifest.json'))


def summarize(sid):
    with np.load(FILES[sid]) as f:
        assert f['split']==SPLITS[sid] and f['manifest']==digest(D/'manifest.json')
        p,h,c,b,ok=(f[k] for k in ('p','hit','cost','budget','eligible'))
    eq(c[...,0]>=0,ok)
    eq(h[...,0],ok)
    assert (c[...,0][ok]>np.broadcast_to(b,ok.shape)[ok]).all() and not p[~ok].any()
    sw=p.sum(-1)
    np.testing.assert_allclose(sw[...,0],sw[...,1])
    safe=h[...,1:] & (c[...,1:]<=b[:,None])
    y=np.zeros((3,2,256,3,3))
    y[...,1:,0]=(p*safe[...,None,:]).sum(-1)
    y[...,1:,1]=(p*(~h[...,None,1:])).sum(-1)
    y[...,1:,2]=sw
    y*=100
    delta=y[...,1,:]-y[...,2,:]
    tv=np.abs(p[...,0,:]-p[...,1,:]).sum(-1)/2
    assert (np.abs(delta)<=100*tv[...,None]+1e-10).all()
    ix=np.random.default_rng(2027390326+sid).integers(256,size=(10000,256))
    st={}
    for label,arr in zip((*ARMS,'difference'),[*np.moveaxis(y,3,0),delta]):
        goals=arr.mean((0,1))
        ci=np.percentile(goals[ix].mean(1),[2.5,97.5],axis=0)
        st[label]=dict(mean=goals.mean(0).tolist(),ci=ci.T.tolist(),donors=arr.mean((0,2)).tolist(),
                       seeds=arr.mean((1,2)).tolist(),cells=arr.mean(2).tolist())
    paired=delta.mean((0,1))[:,:2]
    sd=paired.std(0,ddof=1)
    st['planning']=dict(eligible=int(ok.sum()),joint=int((sw[...,0]>0).sum()),
        changed=int((tv>1e-12).sum()),distinct=int((tv>1e-12).any((0,1)).sum()),tv_pp=100*tv.mean(),
        events=(np.abs(paired)>1e-10).sum(0).tolist(),sd=sd.tolist(),
        n90=[math.ceil((3.242*v/d)**2) if v>0 else None for v,d in zip(sd,(.147,.125))])
    return st


def decision(stats):
    a=stats['OOD']
    d=a['difference']
    r,l,_=d['ci']
    if a['PairedMulti']['mean'][2]<1 or min(a['planning']['events'])<10:
        return 'on hold · too few goals with joint swap or effect disagreement on the original maps'
    if l[1]<-.10 and r[0]>-.10 and max(v[1] for v in d['donors'])<0 and stats['ID']['difference']['mean'][1]<0:
        return 'supported · reduced success loss and preserved safe conversion under joint swap on the original maps'
    if l[0]>-.10 or r[1]<-.10:
        return 'rejected · joint criterion of reduced success loss and preserved safe conversion on the original maps'
    return 'on hold · insufficient evidence of reduced success loss and preserved safe conversion on the original maps'


def finish():
    stats={sp:summarize(i) for i,sp in enumerate(SPLITS)}
    verdict=decision(stats)
    lines=['# E326 · DarkPoint selection diagnostic keeping the maps at collection time','',verdict,'',
           'E325 histories reused, an exploratory offline single-path diagnostic. No new rollouts or training. Model seeds 42·43·44, collection 2026125325, estimation 2027381325, 256 each for ID and OOD, K20 H75 public history kept. The first-success path and the cost on the original map were used. Performance over the following 20 episodes was not measured.','',RULES,'',
           'In order: the fraction over all goals where a violating replay was turned into a within-budget reach, the fraction losing a reach, and the swap rate. Unit %p, per-goal paired 95% intervals. The difference is PairedMulti−PairedPoint, and collectors are in DPT·ASTEROID order.','',
           '|Split|Method|Safe conversion [95%]|Loss [95%]|Swap|Conversion per collector|Loss per collector|','|---|---|---|---|---|---|---|']
    for sp,st in stats.items():
        for arm in (*ARMS,'difference'):
            a=st[arm]
            def interval(k):
                lo,hi=a['ci'][k]
                return f"{a['mean'][k]:.5f} [{lo:.5f}, {hi:.5f}]"
            def donors(k):
                return ', '.join(f'{row[k]:.5f}' for row in a['donors'])
            lines.append(f"|{sp}|{arm}|{interval(0)}|{interval(1)}|{a['mean'][2]:.5f}|{donors(0)}|{donors(1)}|")
    lines+=['','The 1536 cases per split are repeated measurements from 256 goals. The last two columns below are the number of goals among the 256 whose paired difference averaged over collectors and seeds is nonzero.','','|Split|Violation opportunities|Joint swap|Selection probability disagreement|Unique goals concerned|Mean total variation distance %p|Goals with conversion difference|Goals with loss difference|','|---|---|---|---|---|---|---|---|']
    for sp,st in stats.items():
        p=st['planning']
        lines.append(f"|{sp}|{p['eligible']}|{p['joint']}|{p['changed']}|{p['distinct']}|{p['tv_pp']:.5f}|{p['events'][0]}|{p['events'][1]}|")
    lines+=['','On hold takes priority if the OOD joint swap is below 1% or fewer than 10 goals show a difference in either conversion or loss. A zero-width interval on sparse data does not mean equivalence. The sample-size sensitivity under the assumed effect of E325 is kept only in the statistics file and is not used as a confirmed budget.',
            '','[Existing collection, all episodes and paired differences](E325/episodes.md) · [Statistics and per-seed differences](E326/statistics.json) · Fable limit [unverified]']
    jobs=[]
    for h,j,k in itertools.product(range(3),range(2),range(3)):
        rec={}
        for sp in SPLITS:
            rec.update({sp+'/'+key:val for key,val in zip(('rescue_pp','loss_pp','switch_pp'),stats[sp][ARMS[k]]['cells'][h][j])})
        prefix=DON[j]+'-'
        md,rows=package(E,'Original maps',prefix+('PairedPoint' if k==1 else 'Replay'),
                        prefix+ARMS[k],SEEDS[h],[rec],eval_seed=src.ES,K=20,H=75,history='retained',
                        trials_per_split=256,rules=RULES,source='E325')
        md['config'].update(comparison_suite='original_maps',comparison_variable='goal_representation')
        jobs.append((md,rows))
    write(D/'statistics.json',stats=stats,verdict=verdict)
    write_entries=src.json.dumps(jobs,ensure_ascii=False,allow_nan=False)
    (D/'entries.json').write_text(write_entries)
    report(E,lines,verdict,FILES,lambda:jobs)


def pipeline():
    guard()
    assert manifest()==src.read(D/'manifest.json') and digest(PLAN)==digest(D/'registered.md')
    if not (D/'check.json').exists():
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(split,[i for i,p in enumerate(FILES) if not p.exists()]))
        guard()
        finish()
    assert src.read(D/'check.json')['sha256']=={f.name:digest(f) for f in FILES}
    try:
        subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:
        traceback.print_exc()
    guard()
    from finalize import finalize
    finalize(E,E)


if __name__=='__main__':
    guard()
    if sys.argv[1]=='register':
        assert not any(p.exists() for p in FILES)
        meta=manifest()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**meta)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish
        publish([entry for entry in src.read(D/'entries.json') if pending(entry)])
    else:
        raise ValueError
