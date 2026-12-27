"""Alternative calculation by cycling through the eligible assignments."""
import json
from matched_spec import *
tot=[]
for s in SEEDS:
    for sp in SPLITS:
        with np.load(raw(E,s,'Fork',sp)) as f, np.load(out(E)/f's{s}/maps.npz') as table:
            lane,k=f['lane'],f['k']
            sel=k>1
            repl=f['replacement']
            for h in HEADS:
                prop,bad,pot=[f[h+x] for x in ('proposal','bad','potential')]
                flags=bad[:,:,0]+2*bad[:,:,1]
                cls=(prop[:,:,0]!=repl[:,None,0])+2*(prop[:,:,1]!=repl[:,None,1])
                possible=cls[:,:,None]==cls[:,None,:]
                order=np.argsort(~possible,axis=2)
                count=possible.sum(2)
                rank=possible.cumsum(2).diagonal(axis1=1,axis2=2)-1
                row=np.arange(len(k))[:,None]
                col=np.arange(N)[None,:]
                m=np.zeros((len(k),N,2))
                for step in range(N):
                    mask=flags[row,order[row,col,(rank+step)%count]]
                    assert (mask & cls == mask).all()
                    for j in (1,2,3):assert ((mask==j).sum(1)==(flags==j).sum(1)).all()
                    result=pot[row,col,mask,:2]
                    m+=result*((step<count)/count)[:,:,None]
                a=pot[row,col,flags,:2]
                den=np.bincount(lane[sel],minlength=256)
                for name,arr in [('Target',a),('Matched',m)]:
                    for j in range(2):
                        vals=np.bincount(lane[sel],arr[sel,:,j].mean(1),minlength=256)
                        np.testing.assert_allclose(vals[den>0]/den[den>0],table[sp+name+h][den>0,j],atol=1e-11)
                tot.append(len(k))
print('cyclic allocation, exact changes, paired R and C verified on',sum(tot),'prefix/head combinations including episode 1')
d=out(E)
jobs=json.loads((d/'entries.json').read_text())
for m,rows in jobs:
    receipt=json.loads((d.parent/'wandb'/(m['id']+'.json')).read_text())
    assert len(rows)==receipt['length']==(40 if m['job_type']=='train' else 20) and receipt['sha']==m['config']['data_sha256']
print(len(jobs),'runs verified')
