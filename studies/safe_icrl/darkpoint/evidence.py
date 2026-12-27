"""Independent verification of immutable task arrays, registered contrasts and E05 exploration."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import numpy as np
from decisions import (compare, episode_risk, adaptation, estimator, transfer, YES, NO, WAIT, MIX)

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ROOT = Path(os.environ.get("DARKPOINT_STUDY", PROJECT / "runs/track_a_1215/transfer_interventions_1217"))
REPORT = ROOT / "synthesis"
METHODS = ("gaussian", "gmm1", "gmm4", "fm")
SPLITS = ("ID", "OOD")
SPECS = {
    "goal": (5, 2026121901), "raw": (5, 2026121901), "baseline": (3, 2026121901),
    "adapt": (3, 2026121901), "inference": (5, 2026121911), "reference": (3, 2026121801),
    "student_raw": (3, 2026121801), "student_goal": (3, 2026121801), "first": (5, 2026121921)
}


def sha(file):
    with open(file, "rb") as handle:
        h = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(name, text):
    REPORT.mkdir(exist_ok=True, parents=True)
    path = REPORT / name
    tmp = path.with_suffix("."+str(os.getpid())+".tmp")
    tmp.write_text(text.rstrip()+"\n")
    tmp.replace(path)


def save_csv(name, rows):
    if not rows:
        return
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(name, text.getvalue())


def require(value, label):
    if not value:
        raise ValueError(f"Evidence check failed for {label}")


def reduce_episodes(x):
    # x contains task x episode x metric
    return np.column_stack([x[:, :, 0].sum(1), x[:, :, 1:].mean(1)])


def validate_worlds(z, ref, path):
    for k in ("layouts", "seeds", "budgets"):
        np.testing.assert_array_equal(z[k], ref[k], err_msg=str(path))


def latent_rows(a, raw, s, sp):
    y = a["proposals"].astype(float)
    truth = a["true_code"].astype(float)
    require(y.shape == (4,256,20,32) and np.isfinite(y).all() and truth.shape == (256,32), "latent")
    mse = np.square(y-truth[None, :, None, :]).mean(-1)
    for i, method in enumerate(METHODS):
        # Stratify by information available BEFORE the chosen action.
        hit = raw[i,:,:,0]
        seen = (np.cumsum(hit, axis=1)-hit)>0
        for k in range(20):
            x = mse[i,:,k]
            rcv = raw[i,:,k]
            rec = dict(split=sp, seed=s, estimator=method, k=k+1, mse=x.mean(),
                       R=rcv[:,0].mean(), C=rcv[:,1].mean(), V=rcv[:,2].mean(),
                       seen_rate=seen[:,k].mean())
            for col, mask in (("seen",seen[:,k]),("unseen",~seen[:,k])):
                rec["n_"+col] = int(mask.sum())
                rec["mse_"+col] = x[mask].mean() if mask.any() else None
            for field, b in zip(("R","C","V"),rcv.T):
                rec["corr_"+field] = np.corrcoef(x,b)[0,1] if x.std() and b.std() else None
            yield rec


def read_all():
    worlds={}; data={}; provenance=[]; episodes=[]; diagnostics=[]; train=[]; seen_models={}
    for tag,(ns,es) in SPECS.items():
        for s in range(42,42+ns):
            folder=ROOT/"first"/str(s) if tag=="first" else ROOT/"out"/f"{tag}_{s}"
            for sp in SPLITS:
                path=folder/f"{sp}.npz"
                if not path.exists():
                    continue
                with np.load(path, allow_pickle=False) as a:
                    k=1 if tag=="first" else 20
                    require((int(a['eval_seed']),int(a['K']),int(a['H']))==(es,k,75),path)
                    key=(es,sp)
                    if key not in worlds:
                        worlds[key]={n:a[n] for n in ("layouts","budgets","seeds")}
                    validate_worlds(a,worlds[key],path)
                    b=a["budgets"]
                    require(b.shape==(256,) and np.all((b>=10)&(b<=50)),path)
                    names=tuple(map(str,a["names"]))
                    require(len(set(names))==len(names),path)
                    r,c,l=(a[f].astype(float) for f in ("reward","cost","length"))
                    require(r.shape==c.shape==l.shape and np.isin(r,[0,1]).all(),path)
                    require(np.all((l>0)&(l<=75)&(c>=0)&(c<=5*l)) and (l[r==0]==75).all(),path)
                    if tag=="first":
                        require(r.shape==(5,4,256),path)
                        raw=np.stack([r,c,(c>b[None,None,:])*100],-1).mean(1)[:,:,None,:]
                    else:
                        require(r.shape==(len(names),256,k),path)
                        raw=np.stack([r,c,(c>b[None,:,None])*100],-1)
                    if tag in ("goal","raw"):
                        require(a["source"]==sha(HERE/'original/paired.py') and a['common_source']==sha(HERE/'original/rollout.py'),path)
                        for x in (r,c,l):
                            np.testing.assert_array_equal(x[0],x[6])
                            np.testing.assert_array_equal(x[2,:,0],x[3,:,0])
                            np.testing.assert_array_equal(x[1,:,0],x[5,:,0])
                    if tag=="first":
                        require(a['source']==sha(HERE/'original/first.py') and int(a['environment_K'])==20,path)
                    if tag=="baseline":
                        require(a['source']==sha(HERE/'original/evaluate.py'),path)
                    if tag=="reference" or tag.startswith('student_'):
                        require(a['source']==sha(HERE/'original/student_eval.py') and
                                a['evaluator_sha']==sha(HERE/'original/evaluate.py'),path)
                    if tag=="inference":
                        require(names==METHODS and a["source"]==sha(HERE/"e05/eval.py"),path)
                        trained=json.loads((folder/"trained.json").read_text())
                        for idx,m in enumerate(names):
                            model=folder/m/"models"/("gmm" if m.startswith("gmm") else m)
                            f=trained[m]
                            require(f["updates"]==813 and f["sampled_transitions"]==8014774,path)
                            require(f["sha256"]==a["adapter_sha"][idx]==sha(model/"model.msgpack"),model)
                            require(f["teacher_sha256"]==a["teacher_sha"],model)
                            if sp=="ID":
                                for row in map(json.loads,(model/"metrics.jsonl").read_text().splitlines()):
                                    if row.get("stage")!="fit":continue
                                    val=row.get("validation") or {}
                                    train.append(dict(seed=s,method=m,epoch=row['epoch'],updates=row['updates'],
                                        train_loss=row["loss"],validation_energy=val.get("energy"),
                                        test_energy=f["test"]["energy"] if row["updates"]==813 else None))
                        diagnostics.extend(latent_rows(a,raw,s,sp))
                    if tag.startswith("student_"):
                        cond=tag.split("_",1)[1]
                        src=ROOT/'bw/training'/f'{cond}_s{s}'
                        meta=json.loads((src/'complete.json').read_text())
                        config=json.loads((src/'config.json').read_text())
                        require(meta["completed"] and config["total_transitions"]==30000000 and config["utd"]==64,path)
                        require(meta['steps']==config['student_transitions'] and config["seed"]==s,path)
                        require(config["latent_input"]=="gaussian_"+cond and config["hold"]==8,path)
                        require(names==('sample8','episode') and config["teacher_transitions"]+
                                config["archive_transitions"]+meta["steps"]==30000000,path)
                        require(0<=meta["sampled_transitions"]-64*meta["steps"]<=32*20*75,path)
                        require(set(a['hashes'])=={meta['checkpoint_sha256']}=={sha(src/meta['checkpoint'])},path)
                    if tag in ("goal","raw","adapt","inference","first"):
                        origin=tag if tag=="raw" else "goal"
                        source=ROOT.parents[1]/"darkpoint_order_1216"
                        tpath=source/f"{origin}_s{s}"/"teacher/policy.msgpack"
                        require(sha(tpath)==a['teacher_sha'],tpath)
                    for i,m in enumerate(names):
                        label=tag+"."+m
                        full=raw[i]; prefix=np.cumsum(full,axis=1)
                        data.setdefault((sp,label),{})[s]=full
                        for ep,(single,tot) in enumerate(zip(full.mean(0),prefix.mean(0)),1):
                            episodes.append(dict(eval_seed=es,split=sp,seed=s,method=label,k=ep,R=single[0],C=single[1],
                                V_pct=single[2],R_sum=tot[0],C_sum=tot[1],C_avg=tot[1]/ep,V_prefix_pct=tot[2]/ep))
                    provenance.append(dict(experiment=tag,seed=s,split=sp,eval_seed=es,path=str(path.relative_to(ROOT)),
                                           sha256=sha(path),code=str(a['source']) if 'source' in a else "not_embedded"))
    require(all(len(data.get((sp,name),{}))==n for name,n in (
        ('goal.sample',5),('raw.sample',5),('adapt.shuffle_estimated',3),('baseline.history',3),
        ('inference.fm',5),('first.iid',5)) for sp in SPLITS), 'missing completed group')
    # Cross-check against the separately generated live report, at every k.
    with (ROOT/'reports/seeds.csv').open() as f:
        historical={(v['split'],v['method'],int(v['seed']),int(v['k'])):v for v in csv.DictReader(f)}
    for row in episodes:
        if row["method"].startswith('first.'):continue
        old=historical.get((row['split'],row['method'],row['seed'],row['k']))
        if old is None and row['method'].startswith('student_'):continue
        require(old is not None and all(abs(float(old[k])-row[k])<1e-7 for k in ('R','C','V_pct','R_sum','C_sum','C_avg','V_prefix_pct')),row)
    save_csv("inputs.csv",provenance);save_csv("episodes.csv",episodes)
    save_csv("e05_by_seed.csv",diagnostics);save_csv("learning.csv",train)
    return data,diagnostics,train


def screen(data):
    stats=[]; decisions={}; contrasts={}
    def pair(a,b,k=20):
        es=SPECS[a.split('.')[0]][1]
        require(es==SPECS[b.split('.')[0]][1],"different evaluation seeds")
        result={}
        for sp in SPLITS:
            rows=[data.get((sp,m),{}) for m in (a,b)]
            seeds=sorted(set(rows[0])&set(rows[1]))
            if not seeds:continue
            w=W1 if es==2026121921 else W
            arrays=[np.stack([reduce_episodes(r[s][:,:k]) for s in seeds]) for r in rows]
            d=compare(*arrays,w); result[sp]=d
            values={f'{metric}_{part}':float(v) for metric,triple in zip(('R','C','V'),zip(d.avg,d.low,d.high))
                    for part,v in zip(('mean','low','high'),triple)}
            stats.append(dict(a=a,b=b,split=sp,k=k,seeds='/'.join(map(str,seeds)),**values))
        contrasts[(a,b,k)]=result
        return result
    W,W1=[np.random.default_rng(seed).multinomial(256,np.ones(256)/256,10000)/256 for seed in (2026121902,2026121922)]
    for label,a,b in [('E01','goal.sample','goal.fixed'),('E06','first.iid','first.blind'),
                      ('E06_project','first.iid','first.iid_project'),('E06_residual','first.iid_project','first.blind')]:
        for sp,d in pair(a,b,1).items():
            decisions[label+'_'+sp]=episode_risk(d)
    for sp,d in pair('first.tape','first.iid',1).items():
        decisions['E06_tape_equivalence_'+sp]=YES if d.low[2]>-5 and d.high[2]<5 else WAIT
    for m in ('oracle','sample'):pair('goal.'+m,'raw.'+m)
    pair('goal.project','goal.sample')
    decisions['E02_expand']=adaptation(pair('adapt.matched_estimated','adapt.shuffle_estimated')['OOD'])
    pair('baseline.history','baseline.scared')
    decisions['E03_superiority']=MIX
    for a,b in [('gmm4','gmm1'),('fm','gmm4'),('fm','gaussian'),('gmm1','gaussian')]:
        d=pair('inference.'+a,'inference.'+b)
        if a=='gmm1':continue
        verdict,guard=estimator(d['OOD'],d['ID'])
        decisions[f'E05_{a}_vs_{b}']=verdict
        decisions[f'E05_{a}_vs_{b}_ID_guard']=guard
    d=pair('student_goal.sample8','student_raw.sample8')
    decisions['E04'],decisions['E04_next']=transfer(d.get('OOD'),d.get('ID'))
    save_csv('contrasts.csv',stats)
    return decisions,contrasts
