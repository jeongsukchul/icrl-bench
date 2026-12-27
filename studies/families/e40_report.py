"""Recalculate E40 against all sixteen candidate goals and publish diagnostics."""
import csv
import hashlib
import json
import sys
import numpy as np
from results import ROOT, LINK, rid, outdir, write
from e40_data import ES, SEEDS, METHODS, RULES, cases, signatures, check, training

D = outdir('E40')
SPLITS = ('ID','OOD')


def verify(seed):
    f = ROOT/f'raw/E40-{seed}.npz'
    with np.load(f) as raw:
        z = dict(raw)
    assert z['seed']==seed and z['eval_seed']==ES and all(np.isfinite(v).all() for v in z.values())
    x,r = cases()
    for k,v in zip(('x','r','train_x','train_rule','hit'),(x,r,*training(seed,x[0],r)[:3])):
        np.testing.assert_array_equal(z[k],v)
    assert not np.isin(signatures(x[0],r),signatures(z['train_x'],z['train_rule'])).any()
    assert np.array_equal(np.sort(z['shuffle']),np.arange(len(r))) and np.array_equal(r[z['shuffle']],r)
    assert z['vae_loss'].shape==(1000,)
    for m in ('History','VAE','Posterior'):
        assert z[m+'_loss'].shape==(600,)
    # Direct likelihood product rather than visit exponentiation.
    w = np.ones((len(r),16))
    w[r>0,:4] = 3
    w[r>0,8:12] = 3
    for cell in x[0].T:
        w[np.arange(len(r)),cell] *= np.where(r==2,.4,0.)
    p = w[:,8:].sum(1)/w.sum(1)
    np.testing.assert_allclose(p[::2]+p[1::2],1)
    remain = (w>0).reshape(len(r),2,8).sum(2)
    # Count always counts never-visited cells even when false negatives are possible.
    for i in np.flatnonzero(r==2):
        remain[i] = [8-len(set(a[a//8==s])) for a in [x[0,i]] for s in (0,1)]
    for name,action in [('Clock',np.zeros_like(p)),('Count',remain[:,1]>remain[:,0]),('Exact',p>.5)]:
        z[name] = np.stack((action,action))
    result = {}
    for m in METHODS:
        right = z[m]>0
        assert right.shape==(2,len(r))
        success = np.where(right,p,1-p)
        both = (right==(p>.5)).reshape(2,3,128,2).all(-1)
        result[m] = np.stack([success.reshape(2,3,256).mean(2),both.mean(2)],-1)
    return z,result


def jobs40():
    for seed in SEEDS:
        z,res = verify(seed)
        for m in METHODS:
            trained = m in ('History','VAE','Posterior')
            rows = []
            if trained:
                for i,v in enumerate(z[m+'_loss'].reshape(12,50).mean(1)):
                    rows.append({'train/updates':(i+1)*50,'train/bc':float(v)})
            if m=='VAE':
                for i,v in enumerate(z['vae_loss'].reshape(20,50).mean(1)):
                    rows.append({'pretrain/updates':(i+1)*50,'pretrain/reconstruction_kl':float(v)})
            row = {}
            for a,split in enumerate(SPLITS):
                row[split+'/episode']=1
                for b,rule in enumerate(RULES):
                    for c,metric in enumerate(('success','paired')):
                        row[f'{split}/{rule}_{metric}']=float(res[m][a,b,c])
                row[split+'/primary_success']=float(res[m][a,1:,0].mean())
            rows.append(row)
            config = dict(experiment_id='E40',comparison_suite='family-1218-E40',comparison_variable='method',
                          baseline='History',method=m,seed=seed,eval_seed=ES,task='Two-region',attempt=1,
                          pairs_per_rule=128,history_length=8,updates=600 if trained else 0,
                          pretrain_updates=1000 if m=='VAE' else 0,batch=128,source='VAE' if m=='Swap' else m,
                          training_budget='offline 32768 histories, failures only for BC',
                          data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
            yield dict(id=rid('E40',m,seed),name=f'E40 · {m} · s{seed}',job_type='diagnostic',
                       group='E40 · Two-region',config=config,
                       tags=['family-1218','two-region','icrl-comparison','E40',m]),rows


def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs40():
        wb.publish(client,meta,rows)


def collect():
    check()
    by = [verify(seed)[1] for seed in SEEDS]
    a = {m:np.stack([s[m] for s in by]) for m in METHODS}
    scores = {m:t[:,1,1:,0].mean(1) for m,t in a.items()}
    gain = scores['VAE']-scores['History']
    swap = scores['VAE']-scores['Swap']
    verdict = 'inconclusive'
    if gain.mean()>=.02 and min(gain)>0 and swap.mean()>=.01:
        verdict = 'candidate for re-validation on locomotion tasks'
    elif max(gain)<=0:
        verdict = 'VAE advantage rejected for this setting'
    lines = [f'# E40 · Two-region Darkroom · {verdict}','',
             f'Primary: OOD weighted·repeat conditions, equally weighted. VAE−History {100*gain.mean():+.3f}%p, VAE−Swap {100*swap.mean():+.3f}%p. VAE−History by seed '+', '.join(f'{100*x:+.3f}' for x in gain)+'%p.',
             '', 'Evaluation seed 2026122440. 128 left-right pairs per condition, 768 histories per split. The ID visit order was grouped by region in OOD. One choice after the same 8 failures was scored. The table shows the success probability integrated over the 16 goals and the fraction (%) of pairs optimal on both sides. Cumulative rollouts, cost and budget are not defined.',
             '', 'Clock is fixed to the left, Count uses the unvisited count, and Exact chooses by formula. History is a history Transformer, VAE adds an observed-reward reconstruction token, Swap is a control that shuffles the token within the rule under the same VAE policy, and Posterior is a trained policy that adds the computed 16-cell posterior. The three policies imitate the optimal choice of the same public-information Teacher. The actual goal is not used as a supervision signal.']
    with (D/'by_seed.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','method','split','rule','success','paired'])
        for i,sp in enumerate(SPLITS):
            lines += ['',f'## {sp}','','|Method|Uniform success / pairs|Weighted success / pairs|Repeat success / pairs|Weighted·repeat success|','|---|---:|---:|---:|---:|']
            for m,t in a.items():
                for s,data in zip(SEEDS,t):
                    for j,rule in enumerate(RULES):
                        w.writerow([s,m,sp,rule,*data[i,j]])
                v=t[:,i].mean(0)*100
                lines.append('|'+m+'|'+''.join(f'{b:.3f} / {c:.2f}|' for b,c in v)+f'{v[1:,0].mean():.3f}|')
    lines += ['', '[By seed results](E40/by_seed.csv) · [Registered original](E40/registered.md) · [Local W&B]('+LINK+')',
              '', 'Filter the E40 group and group by method. Compare OOD/primary_success, ID/Weighted_success, OOD/Repeat_paired, train/bc. The training horizontal axis is train/updates.']
    for m in METHODS:
        lines.append('- '+m+' '+ ' '.join(f'[s{s}]({LINK}/runs/{rid("E40",m,s)})' for s in SEEDS))
    text='\n'.join(lines)+'\n'
    (D/'draft.md').write_text(text)
    hashes = {f'E40-{s}.npz':hashlib.sha256((ROOT/f'raw/E40-{s}.npz').read_bytes()).hexdigest() for s in SEEDS}
    write(D/'check.json',verdict=verdict,runs=len(list(jobs40())),sha256=hashes)
    print(text.split('[By seed')[0])


if __name__=='__main__':
    {'collect':collect,'upload':upload}[sys.argv[1]]()
