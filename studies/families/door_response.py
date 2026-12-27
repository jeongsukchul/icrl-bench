"""E267. Frozen SCOUT, unchanged q update with zero measured flow."""
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch
import door_scout as base
from door_scout import P, REPO, ROOT, DR, ES, CASES, SEEDS, digest, check_first

D, RAW = ROOT/'reports/E267', ROOT/'raw/E267'
SOURCE = ROOT/'raw/E262-trials.json'
NEW = 'SCOUT5Zero'
ARMS = ('DPT','ASTEROID','FMVerify','SCOUT0','SCOUT1','SCOUT5',NEW)
BS = 2026135267


def log(text):
    line = time.strftime('%F %T KST')+' | E267 '+text
    with (ROOT.parent/'RESEARCH.log').open('a') as out:
        print(line,file=out)
    print(line,flush=True)


def guard():
    base.guard()
    if any((D/t).exists() for t in ('STOP','PAUSE')):
        raise SystemExit(8)


def manifest():
    assert base.meta() == json.loads((base.D/'manifest.json').read_text())
    assert digest(SOURCE) == json.loads((base.D/'check.json').read_text())['sha256'][SOURCE.name]
    files = [SOURCE,base.D/'manifest.json',base.D/'check.json',D/'registered.md',Path(__file__)]
    return dict(experiment_id='E267',baseline='ASTEROID',methods=list(ARMS),
                comparison_suite='door267',comparison_variable='observed_vs_zero_response',
                tags=['icrl-comparison','E267','scout','door'],attempt=1,seeds=SEEDS,external_checkpoint_id=0,
                training_budget='frozen door.pt and E235, zero weight updates',eval_seed=ES,bootstrap_seed=BS,
                evaluation_protocol='K1 H20 within trial feedback, ID12 OOD34 x5, 5 q steps, native contact fallback',
                cases=CASES,new_trials=230,expected=2990,primary='OOD SCOUT5 - SCOUT5Zero',
                template='paired success, attempts, opening, original objects, curves, W&B',
                trigger='complete pairs and identical initial rollout prefix',
                sha256={str(f.relative_to(REPO)):digest(f) for f in files})


def zero_trial(model,i):
    import numpy as np
    from door235 import R
    adapt = R.adapt_from_history
    calls = []
    def remove(net, points, pcs, actions, responses, **kwargs):
        assert kwargs['n_steps']==5 and len(pcs)==len(actions)==len(responses)
        calls.append(len(responses))
        return adapt(net,points,pcs,actions,[np.zeros_like(y) for y in responses],**kwargs)
    # base.trial computes observed flow before calling the hook captured here.
    with patch.object(R,'adapt_from_history',remove):
        x = base.trial(model,'SCOUT5',i)
    assert calls == [step['n'] for step in x['trace']]
    x.update(method=NEW,zero_history_lengths=calls)
    return x


def validate_pair(test,reference):
    assert test['zero_history_lengths']==[s['n'] for s in test['trace']]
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
            x=zero_trial(model,i)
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
    verdict=('candidate contribution of the observed response' if delta.mean()>=.05 and lo>0 else
             'stop the claim of a +5%p gain from the observed response' if hi<.05 else 'on hold')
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
    assert len(index)==len(original)==10810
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
            conf,_=package('E267','Door SCOUT feedback','ASTEROID',name,seed,metrics,
                           environment='AmbiguousDoor',K=1,H=20,eval_seed=ES,ID_assets=12,OOD_assets=34,trials=5,
                           history='ignored' if name=='SCOUT0' else 'within trial, contacted transitions')
            conf['job_type']='eval'
            conf['config'].update(comparison_suite='door267',comparison_variable='observed_vs_zero_response',
                                  training_budget='frozen, zero training',source='new' if name==NEW else 'E262',
                                  feedback='zero' if name==NEW else 'ignored' if name=='SCOUT0' else 'observed')
            entries.append((conf,metrics))
    assert len(records)==2990 and len(entries)==13
    def value(m,sp='OOD',k=1):
        x=np.stack([row[k] for row in arrays[m][sp]])
        return x[:,:,-1] if k==1 else x
    objects=np.array([obj.split('_')[0] for sp,obj,_ in CASES if sp=='OOD'])
    delta=(value('SCOUT5')-value(NEW))[0]
    verdict,interval=compare(delta,objects)
    rules=(D/'registered.md').read_text().split('## Conditions and rules')[1].split('## Verdict and stopping')[0]
    lines=['# E267 · SCOUT response input contrast','',f'**{verdict}** · OOD SCOUT5 − SCOUT5Zero {interval}',
           '95% interval from 30,000 paired resamples over the 6 source objects. With a single external model, training variation is not reflected. Existing evaluation worlds reused, exploratory comparison. E262 verdict kept.',
           f'Success only in the observed arm {sum(delta>0)} cases, only in the zero-vector arm {sum(delta<0)} cases. Agreement up to the first contact confirmed.',
           '[All attempts and contrasts by seed](E267/episodes.md) · [Per-trial data](../raw/E267-trials.json)',rules]
    detail=['# E267 · Cumulative success rate by attempt','',rules]
    for sp in ('ID','OOD'):
        lines+=['',f'## {sp}','','|Method [mixed · includes heuristic]|Success rate|Mean attempts|Final opening rate|Δ DPT (%p)|Δ ASTEROID (%p)|','|---|---:|---:|---:|---:|---:|']
        detail+=['',f'## {sp}','','|Method [mixed · includes heuristic]|Seed|Δ DPT (%p)|Δ ASTEROID (%p)|'+'|'.join(map(str,range(1,21)))+'|','|---|---|'+'---:|'*22]
        for m in ARMS:
            dif=[(value(m,sp)-value(b,sp)).mean(1)*100 for b in ARMS[:2]]
            lines.append(f'|{m}|{value(m,sp).mean():.2%}|{value(m,sp,2).mean():.2f}|{value(m,sp,3).mean():.2%}|{dif[0].mean():+.2f}|{dif[1].mean():+.2f}|')
            for j,(s,curve,_,_) in enumerate(arrays[m][sp]):
                ds=[v[j] if s else v.mean() for v in dif]
                detail.append(f'|{m}|{s or "external"}|{ds[0]:+.2f}|{ds[1]:+.2f}|'+ '|'.join(f'{v:.2%}' for v in curve.mean(0))+'|')
        lines+=['',f'{sp} secondary contrasts SCOUT5Zero−SCOUT0 {(value(NEW,sp)-value("SCOUT0",sp)).mean()*100:+.2f}%p, SCOUT5−SCOUT0 {(value("SCOUT5",sp)-value("SCOUT0",sp)).mean()*100:+.2f}%p. External-model differences are relative to the three-seed mean of our own model.']
    lines+=['','## OOD success rate by source object','','|Method [mixed · includes heuristic]|'+'|'.join(np.unique(objects))+'|','|---|'+'---:|'*6]
    for m in ARMS:
        lines.append('|'+m+'|'+'|'.join(f'{value(m)[:,objects==u].mean():.2%}' for u in np.unique(objects))+'|')
    lines+=['','W&B ID/success_by_attempt and OOD/success_by_attempt against attempt.']
    raw=ROOT/'raw/E267-trials.json'
    for path,payload in [(raw,records),(D/'entries.json',entries)]:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False))
        tmp.replace(path)
    (D/'episodes.md').write_text('\n'.join(detail)+'\n')
    report('E267',lines,verdict,[raw],lambda:entries)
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
                        raise RuntimeError(f'E267-{gpu} failed {rc}')
            n=len(list(RAW.glob('*.json')))
            if not children and n==230:
                break
            if not children:
                for gpu in (2,4,7,0,1,5,6):
                    if len(children)>=4:break
                    if not base.idle(gpu):continue
                    with (ROOT/'logs'/f'E267-{gpu}.log').open('a') as out:
                        children[gpu]=subprocess.Popen(['bash',str(P/'device.sh'),str(gpu),f'E267-{gpu}',Path(__file__).name],stdout=out,stderr=subprocess.STDOUT)
            status=f'{n}/230 saved, V100 {list(children)}'
            log(status)
            (D/'status.md').write_text('# E267\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Pre-registered design](registered.md)\n')
            time.sleep(20)
        if not (D/'check.json').exists():
            finish()
        try:
            subprocess.run([sys.executable,'-Bu',__file__,'sync'],timeout=120,check=True)
        except Exception:
            traceback.print_exc()
        guard()
        from finalize import finalize
        finalize('E267','E267')
        log('Publication complete')


if __name__=='__main__':
    guard()
    mode=sys.argv[1]
    if mode=='register':
        assert (D/'registered.md').read_bytes()==(REPO/'research/protocols/20261222_scout_response.md').read_bytes()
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
