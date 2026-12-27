"""E269. Frozen SCOUT, unchanged q update with within-contact permutations at flow_embed only."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import door_response as previous
import door_scout as base
from door_scout import P, REPO, ROOT, DR, ES, CASES, SEEDS, digest, check_first

D, RAW = ROOT/'reports/E269', ROOT/'raw/E269'
SOURCE = ROOT/'raw/E267-trials.json'
NEW = 'SCOUT5Shuffle'
ARMS = ('DPT','ASTEROID','FMVerify','SCOUT0','SCOUT1','SCOUT5','SCOUT5Zero',NEW)
BS = 2026135269


def log(text):
    line = time.strftime('%F %T KST')+' | E269 '+text
    with (ROOT.parent/'RESEARCH.log').open('a') as out:
        print(line,file=out)
    print(line,flush=True)


def guard():
    base.guard()
    if any((D/t).exists() for t in ('STOP','PAUSE')):
        raise SystemExit(8)


def manifest():
    assert previous.manifest() == json.loads((previous.D/'manifest.json').read_text())
    assert digest(SOURCE) == json.loads((previous.D/'check.json').read_text())['sha256'][SOURCE.name]
    files = [SOURCE,P/"door_response.py",previous.D/'manifest.json',previous.D/'check.json',D/'registered.md',Path(__file__)]
    return dict(experiment_id='E269',baseline='ASTEROID',methods=list(ARMS),
                comparison_suite='door269',comparison_variable='paired_vs_shuffled_flow',
                tags=['icrl-comparison','E269','scout','door'],attempt=1,seeds=SEEDS,external_checkpoint_id=0,
                training_budget='frozen door.pt and E235, zero weight updates',eval_seed=ES,bootstrap_seed=BS,
                evaluation_protocol='K1 H20 within trial feedback, ID12 OOD34 x5, 5 q steps, native contact fallback',
                cases=CASES,new_trials=230,expected=3220,primary='OOD SCOUT5 - SCOUT5Shuffle',
                template='paired success, attempts, opening, original objects, curves, W&B',
                trigger='complete pairs and identical initial rollout prefix',
                sha256={str(f.relative_to(REPO)):digest(f) for f in files})


def spatial_trial(model, i):
    """Keep original flow available to pcd_before + flow, replace only the linear layer's input."""
    import torch
    import numpy as np
    enc = model.outcome_enc
    permutations = []
    calls = []
    positions = []

    def permute(layer, args):
        flow, = args
        n, points, xyz = flow.shape
        assert (points, xyz) == (1200, 3) and n > 0
        while len(permutations) < n:
            rng = np.random.default_rng([BS, ES+i, len(permutations)])
            order = rng.permutation(points)
            assert np.array_equal(np.sort(order), np.arange(points))
            permutations.append(torch.as_tensor(order, device=flow.device))
        calls.append(n)
        idx = torch.stack(permutations[:n])
        return (flow.gather(1, idx.unsqueeze(-1).expand_as(flow)),)

    def audit_position(layer, args):
        positions.append(len(args[0]))

    with enc.flow_embed.register_forward_pre_hook(permute), enc.pcd_embed.register_forward_pre_hook(audit_position):
        x = base.trial(model, 'SCOUT5', i)
    assert positions == calls
    x.update(method=NEW, shuffled_history_lengths=calls, shuffle_seed=[BS, ES+i])
    return x


def validate_pair(test,reference):
    assert test['shuffle_seed'] == [BS,test['eval_seed']]
    assert test['shuffled_history_lengths'] == [t['n'] for t in test['trace'] if t['n'] for _ in range(5)]
    for j,ref in enumerate(reference['trace']):
        step = test['trace'][j]
        assert step['n']==ref['n'] and step['cloud']==ref['cloud']
        if ref['n']:
            return
        check_first(ref,step)
        assert (step['hit'],step['tested']) == (ref['hit'],ref['tested'])
    assert reference['success']==test['success']


def worker():
    from door235 import R,torch,get_task_config,write,CASES as actual
    assert [list(c) for c in actual]==CASES
    assert torch.cuda.device_count()==1 and 'V100' in torch.cuda.get_device_name(0)
    model=R.SCOUT(get_task_config('door').model)
    model.load_checkpoint_dict(torch.load(DR/'door.pt',map_location='cpu',weights_only=True))
    model.to('cuda').eval()
    for i in sorted(range(230),key=lambda i:(i%5,i%60,i)):
        guard()
        dest=RAW/f'{i:03d}.json'
        with (D/f'case-{i}.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            x=spatial_trial(model,i)
            validate_pair(x,json.loads((base.RAW/f'SCOUT5-{i:03d}.json').read_text()))
            write(dest,x)
            print(time.strftime('%T'),i,x['attempts'],flush=True)


def compare(delta,obj):
    import numpy as np
    ids,group,count=np.unique(obj,return_inverse=True,return_counts=True)
    assert delta.shape==(170,) and len(ids)==6
    sums=np.bincount(group,weights=delta)
    draws=np.random.default_rng(BS).integers(0,6,(30000,6))
    lo,hi=np.quantile(sums[draws].sum(1)/count[draws].sum(1),[.025,.975])
    verdict=('candidate contribution of the position-displacement pairing' if delta.mean()>=.05 and lo>0 else
             'stop the claim of a +5%p gain from the position-displacement pairing' if hi<.05 else 'on hold')
    return verdict,f'{delta.mean()*100:+.2f}%p [{lo*100:+.2f}, {hi*100:+.2f}]'


def finish():
    import numpy as np
    from door_scout_finish import validate
    from shape_publish import package, report
    guard()
    assert json.loads((D/'manifest.json').read_text())==manifest()
    assert len(list(RAW.glob('*.json')))==230
    original=json.loads(SOURCE.read_text())
    index={(r['method'],r['seed'],r['eval_seed']):r for r in original}
    assert len(index)==len(original)==2990
    records,entries,arrays=[],[],{}
    for name in ARMS:
        arrays[name]={}
        for seed in ([0] if name.startswith('SCOUT') else SEEDS):
            group=[]
            for i in range(230):
                if name==NEW:
                    x=json.loads((RAW/f'{i:03d}.json').read_text())
                    assert x['method']==NEW
                    validate(dict(x,method='SCOUT5'),'SCOUT5',i,0)
                    validate_pair(x,index['SCOUT5',0,ES+i])
                else:
                    x=index[name,seed,ES+i]
                    validate(x,name,i,seed)
                group.append(x)
            records.extend(group)
            metrics=[dict(attempt=j+1) for j in range(20)]
            for sp,size in [('ID',60),('OOD',170)]:
                sub=[x for x in group if x['split']==sp]
                assert len(sub)==size
                times=np.array([x['attempts'] for x in sub])
                angle=np.array([x['opening'] for x in sub])
                curve=((angle[:,None]>.9)&(times[:,None]<=np.arange(1,21))).astype(float)
                for j,m in enumerate(metrics):
                    m[sp+'/success_by_attempt']=float(curve[:,j].mean())
                metrics[-1].update({sp+'/mean_attempts':float(times.mean()),sp+'/final_opening':float(angle.mean())})
                arrays[name].setdefault(sp,[]).append((seed,curve,times,angle))
            conf,_=package('E269','Door SCOUT spatial feedback','ASTEROID',name,seed,metrics,
                           environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,ID_assets=12,OOD_assets=34,trials=5,
                           history='ignored' if name=='SCOUT0' else 'within trial, contacted transitions')
            conf['job_type']='eval'
            conf['config'].update(comparison_suite='door269',comparison_variable='paired_vs_shuffled_flow',
                                  training_budget='frozen, zero training',source='new' if name==NEW else 'E267',
                                  feedback='permuted' if name==NEW else 'zero' if name=='SCOUT5Zero' else 'ignored' if name=='SCOUT0' else 'observed')
            entries.append((conf,metrics))
    assert len(records)==3220 and len(entries)==14
    def value(m,sp='OOD',k=1):
        x=np.stack([row[k] for row in arrays[m][sp]])
        return x[:,:,-1] if k==1 else x
    objects=np.array([obj.split('_')[0] for sp,obj,_ in CASES if sp=='OOD'])
    delta=(value('SCOUT5')-value(NEW))[0]
    verdict,interval=compare(delta,objects)
    rules=(D/'registered.md').read_text().split('## Conditions and rules')[1].split('## Verdict and stopping')[0]
    lines=['# E269 · SCOUT position-displacement pairing contrast','',f'**{verdict}** · OOD SCOUT5 − SCOUT5Shuffle {interval}',
           '95% interval from 30,000 paired resamples over the 6 source objects. With a single external model, training variation is not reflected. Existing evaluation worlds reused, exploratory comparison. E267 verdict kept.',
           f'Success only with the original pairing {sum(delta>0)} cases, only in the permuted arm {sum(delta<0)} cases. Agreement up to the first contact confirmed.',
           '[All attempts and contrasts by seed](E269/episodes.md) · [Per-trial data](../raw/E269-trials.json)',rules]
    detail=['# E269 · Cumulative success rate by attempt','',rules]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|Method [mixed · includes heuristic]|Success rate|Mean attempts|Final opening rate|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        detail+=['',f'## {sp}','','|Method [mixed · includes heuristic]|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in ARMS:
            dif=[(value(m,sp)-value(b,sp)).mean(1)*100 for b in ARMS[:2]]
            lines.append(f'|{m}|{value(m,sp).mean():.2%}|{value(m,sp,2).mean():.2f}|{value(m,sp,3).mean():.2%}|{dif[0].mean():+.2f}|{dif[1].mean():+.2f}|')
            for j,(s,curve,_,_) in enumerate(arrays[m][sp]):
                ds=[v[j] if s else v.mean() for v in dif]
                detail.append(f'|{m}|{s or "external"}|{ds[0]:+.2f}|{ds[1]:+.2f}|'+ '|'.join(f'{v:.2%}' for v in curve.mean(0))+'|')
        lines+=['',f'{sp} secondary contrasts SCOUT5Shuffle−SCOUT5Zero {(value(NEW,sp)-value("SCOUT5Zero",sp)).mean()*100:+.2f}%p, SCOUT5−SCOUT0 {(value("SCOUT5",sp)-value("SCOUT0",sp)).mean()*100:+.2f}%p. External-model differences are relative to the three-seed mean of our own model.']
    lines+=['','## OOD success rate by source object','','|Method [mixed · includes heuristic]|'+'|'.join(np.unique(objects))+'|','|---|'+'---:|'*6]
    for m in ARMS:
        lines.append('|'+m+'|'+'|'.join(f'{value(m)[:,objects==u].mean():.2%}' for u in np.unique(objects))+'|')
    lines+=['','W&B ID/success_by_attempt and OOD/success_by_attempt against attempt.']
    raw=ROOT/'raw/E269-trials.json'
    for path,payload in [(raw,records),(D/'entries.json',entries)]:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False))
        tmp.replace(path)
    (D/'episodes.md').write_text('\n'.join(detail)+'\n')
    report('E269',lines,verdict,[raw],lambda:entries)
    log(verdict+' '+interval)


def pipeline():
    assert json.loads((D/'manifest.json').read_text())==manifest()
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        children={}
        while True:
            guard()
            for gpu,proc in list(children.items()):
                rc=proc.poll()
                if rc is not None:
                    del children[gpu]
                    if rc not in (0,8):
                        raise RuntimeError(f'E269-{gpu} failed {rc}')
            n=len(list(RAW.glob('*.json')))
            if not children and n==230:
                break
            if not children:
                for gpu in (2,4,7,0,1,5,6):
                    if len(children)>=4:break
                    if not base.idle(gpu):continue
                    with (ROOT/'logs'/f'E269-{gpu}.log').open('a') as out:
                        children[gpu]=subprocess.Popen(['bash',str(P/'device.sh'),str(gpu),f'E269-{gpu}',Path(__file__).name],stdout=out,stderr=subprocess.STDOUT)
            status=f'{n}/230 saved, V100 {list(children)}'
            log(status)
            (D/'status.md').write_text('# E269\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Pre-registered design](registered.md)\n')
            time.sleep(20)
        if not (D/'check.json').exists():
            finish()
        try:
            subprocess.run([sys.executable,'-Bu',__file__,'sync'],timeout=120,check=True)
        except Exception:
            traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E269','E269')
        log('Publication complete')


if __name__=='__main__':
    guard()
    mode=sys.argv[1]
    if mode=='register':
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_scout_spatial.md').read_bytes()
        with (D/'manifest.json').open('x') as f:json.dump(manifest(),f,ensure_ascii=False)
    elif mode=='sync':
        from length_finish import publish,pending
        publish([x for x in json.loads((D/'entries.json').read_text()) if pending(x)])
    elif mode=='pipeline':
        pipeline()
    elif mode.isdigit():
        py=Path.home()/'miniconda3/envs/fasttd3/bin/python'
        if 'fasttd3' not in sys.executable:os.execv(str(py),[str(py),'-Bu',__file__,mode])
        worker()
