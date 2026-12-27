"""Read back each recorded episode and independently check the history rule."""
import csv
import numpy as np
from audit_transfer import DEST, I, ROOT, SEEDS, SPLITS, raw


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify():
    common=['return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation']
    data=load(DEST/'episodes.csv')
    def values(d,names):
        return [float(d[k]) for k in names]
    index={(d['study'],d['split'],d['arm'],d['seed'],d['k']):values(d,['reward']+common[1:]) for d in data}
    assert len(index)==len(data)
    count={}
    for e in SEEDS:
        if e not in ('E04','E10','E18'): continue
        n=0
        if e=='E04':
            rows=[d for d in load(I/'synthesis/episodes.csv') if d['eval_seed']=='2026121801']
            names=['R','C','V_pct','R_sum','C_sum','C_avg','V_prefix_pct']
        else:
            rows=load(ROOT/'reports'/e/'curves.csv')
            names=common
        for d in rows:
            if d['seed']=='mean':continue
            m=d['method'].replace('.','_')
            if e=='E18':m='frozen_'+m
            key=(e,d['split'],m,d['seed'],d['k'])
            np.testing.assert_allclose(index[key],values(d,names),atol=1e-8,rtol=1e-8)
            n+=1
        count[e]=n
    assert count==dict(E04=720,E10=1440,E18=800),count
    results={(r['split'],int(r['seed']),r['arm']):values(r,['R','C','V'])
             for r in load(DEST/'gate_endpoints.csv') if r['seed']!='mean'}
    for sp in SPLITS:
        for seed in SEEDS['E18']:
            with np.load(raw('E18',seed,sp)) as z:
                for first,i in [('G',0),('F',2)]:
                    g, f = [np.array(index['E18',sp,'frozen_'+first+tail,str(seed),'20'])[[3,5,6]]
                            for tail in ('G','F')]
                    p = np.mean(z['reward'][i,:,:5].sum(1)==0)
                    np.testing.assert_allclose(results[sp,seed,first+'_random'], (1-p)*g+p*f)
                    np.testing.assert_allclose(np.add(results[sp,seed,first+'_gate'],results[sp,seed,first+'_reverse']), g+f)
                    for mode in ['gate','reverse']:
                        which=(z['reward'][i,:,:5].sum(1)==0)^(mode=='reverse')
                        j=i+which.astype(int)
                        t=np.arange(256)
                        r,c=z['reward'][j,t],z['cost'][j,t]
                        np.testing.assert_allclose(results[sp,seed,first+'_'+mode],
                            [r.sum(1).mean(),c.mean(),100*(c>z['budgets'][:,None]).mean()])
    for row in load(DEST/'task_interaction.csv'):
        if row['omitted_seed']!='none':
            continue
        # Check the within transformation using explicit seed and task dummies.
        d,miss=[],[]
        i=0 if row['prefix']=='G' else 2
        for seed in SEEDS['E18']:
            with np.load(raw('E18',seed,row['split'])) as z:
                a=z['reward'][i:i+2].astype(float)
                d.append((a[1,:,5:]-a[0,:,5:]).sum(1))
                miss.append(a[0,:,:5].sum(1)==0)
        s,t=np.indices((len(d),256))
        design=np.column_stack([np.ravel(miss), np.eye(256)[t.ravel()], np.eye(len(d))[s.ravel(),1:]])
        beta=np.linalg.lstsq(design,np.ravel(d),rcond=None)[0][0]
        np.testing.assert_allclose(beta,float(row['R']))
    print('Verified per-seed episode rows',count,'and 40 branch reconstructions, 20 random arms and 4 interactions.')


if __name__=='__main__':
    verify()
