"""E153 checks using rule masks and true tasks only AFTER candidate allocation."""
from matched_spec import *
from shape_publish import package

def training_entry(s):
    path=modeldir(E,s)/'FitEvidence.msgpack'
    info=json.loads(path.with_suffix('.json').read_text())
    assert digest(path)==info['sha'] and info['protocol']==digest(PLAN)
    rows=info['rows']
    m,_=package('E153','HiddenRoute learned calibration','Matched','FitEvidence',s,rows,
                environment='HiddenRoute',protocol_sha=digest(PLAN),eval_seed=ES)
    m['job_type']='train'
    m['config'].update(comparison_suite='Matched-E153',comparison_variable='allocation',
        training_budget='4000 x 1024, 336 train + 48 validation',updates=4000)
    m['tags']+=['failure-evidence','matched-prefix','HiddenRoute']
    return m,rows

def diagnostics():
    assert E==153
    lines=['# E153 training on observed outcomes and post-hoc diagnostics','',
        'The 48 validation maps were used to select the activation axis of the calibrator. Smaller BCE is better. 336 training maps per seed, 4000 × 1024 transitions drawn with replacement.','',
        '|Seed|Training transitions|Cost positive %|Reward positive %|Signal predicted by corridor·goal|Validation BCE|Code-swap BCE|',
        '|---|---|---|---|---|---|---|']
    for s in SEEDS:
        data=json.loads((modeldir(E,s)/'validation.json').read_text())
        assert data['source']==digest(modeldir(130,s)/'attempts.npz')
        a,b=[np.array(data[k])[np.arange(2),data['order']].mean() for k in ['validation','shuffled']]
        g,y=data['train_rate']
        fields='cost·reward' if data['order']==[0,1] else 'reward·cost'
        lines.append(f"|{s}|{data['transitions']}|{100*g:.4f}|{100*y:.4f}|{fields}|{a:.6f}|{b:.6f}|")
    lines+=['','Diagnostics are weighted by the number of eligible histories over all seeds. This is distinct from the map-uniform mean of the primary verdict. All is k≥2. The three probabilistic estimators and 8 candidates are aggregated together. Precision and recall are compared against the hand-written verdict. False alarm is the fraction of histories where the actual code was judged contradictory. The last column is the fraction of candidates with a changed corridor among histories where the corridor was confirmed. — is shown when there is no denominator.','',
        '|Split|Episode|Axis|Histories|Flagged %|Permutation-variable %|Precision %|Recall %|Actual-code false alarm %|Replacement failure %|Confirmed corridor changed %|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    def pct(x,n):
        return f'{100*x/n:.3f}' if n else '—'
    for sp in SPLITS:
        chunks=[]
        for s in SEEDS:
            with np.load(raw(E,s,'Fork',sp)) as f:
                fields={key:f[key] for key in ['known','k','truth_score','fallback']}
                for key in ['rule','score','bad','proposal']:
                    fields[key]=np.stack([f[h+key] for h in HEADS[1:]],1)
                fields['possible']=fields['proposal']!=f['replacement'][:,None,None,:]
                chunks.append(fields)
        d={key:np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
        flag=d['score']>.5
        assert np.array_equal(d['bad'],flag&d['possible'])
        for i in (0,*range(1,21)):
            sel=(d['k']==i if i else d['k']>1)
            for a,name in enumerate(('corridor','goal')):
                sig=flag[sel,...,a]
                rule=d['rule'][sel,...,a]
                edit=d['bad'][sel,...,a]
                mix=edit.any(2)&(d['possible'][sel,...,a]&~edit).any(2)
                tp=(sig&rule).sum()
                kn=edit[d['known'][sel]]
                vals=[pct(sig.sum(),sig.size),pct(mix.sum(),mix.size),pct(tp,sig.sum()),pct(tp,rule.sum()),
                      pct((d['truth_score'][sel,a]>.5).sum(),sel.sum()),pct(d['fallback'][sel,a].sum(),sel.sum()),
                      pct(kn.sum(),kn.size) if a==0 else '—']
                lines.append(f"|{sp}|{i or 'All'}|{name}|{sel.sum()}|"+'|'.join(vals)+'|')
    (out(E)/'diagnostics.md').write_text('\n'.join(lines)+'\n')
