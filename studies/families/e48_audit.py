"""Independent checks of the registered design, policy decisions and episode metrics."""
import numpy as np, sys, csv
from e48_report import *
from e46 import layout,t,nn
sys.path.insert(0,str(BASE/'dark_transfer_1217'))
from maps import sample_hazards

def design():
    goals,risks,budgets=[],[],[]
    for es,si in product(EVAL,range(2)):
        rng=np.random.default_rng([es,si,32])
        lo,hi=(.94,1.16) if si else (.55,.88)
        xy=rng.uniform(lo,hi,(32,2)).astype('f')
        g=xy[:,None]*np.array([[1,1],[1,-1],[-1,1],[-1,-1]],'f')
        goals.append(g)
        risks.append(sample_hazards(g,np.random.default_rng([es,si,9003])))
        rng.random((32,4))
        budgets.append(rng.uniform(10,50,32).astype('f'))
    return tuple(np.concatenate(q) for q in (goals,risks,budgets))
def audit(s):
    g,h,b=design()
    bank=BASE/f'dark_transfer_1217/out/student{s}/posterior_maps.npz'
    maps=np.load(bank)
    pub=[np.concatenate((g[:,0],h.reshape(N,-1)),1)]
    for k in ('train','val'):
        pub.append(np.concatenate((maps[k+'_goals'][:,0],maps[k+'_hazards'].reshape(len(maps[k+'_goals']),-1)),1))
    assert len(np.unique(np.concatenate(pub),axis=0))==1600
    p=dict(np.load(frozen(s)))
    fit=dict(np.load(fitted(s)))
    assert fit['bank']==sha(bank)
    for name,w in p.items():
        if name.endswith('_sha'):assert w==sha(B/'models/E46'/(name[:-4]+'.pt'))
    p.update(fit)
    stats,first,zs={},{},{}
    for group in GROUPS:
        y,_,_=load(group,s)
        with np.load(raw(group,s)) as f:
            for key,ref in zip(('goals','hazards','budget'),(g,h,b)):np.testing.assert_array_equal(f[key],ref)
            for record,arr in [(stats,y),(first,f['first']),(zs,f['startz'])]:
                record.update(zip(GROUPS[group],arr))
    def match(m,ref,sel,full=False):
        np.testing.assert_array_equal(stats[m][sel][:,:6 if full else 3],stats[ref][sel][:,:6 if full else 3])
        for record in (first,zs):np.testing.assert_allclose(record[m][sel],record[ref][sel],atol=3e-5)
    single=lambda m: (stats[m][...,4]&(stats[m][...,4]+1))==0
    for m in ['Switch','Recode','Zero']:
        np.testing.assert_array_equal(single(m),single('FM'))
        match(m,'FM',~single(m),True)
    for m in ('Recode','Exact'):match(m,'Teacher',single(m))
    for m in ('Exp','InvSqrt'):match(m,'FM',np.s_[:,:,0],True)
    # Replay the actuator inputs, sampling all methods at early and late rounds.
    c,x=layout(g,h)
    def net(name,u):
        for d in range(3):
            key=name+str(d)
            u=u@t.tensor(p[key+'w'])+t.tensor(p[key+'b'])
            if d<2:u=(nn.functional.elu if name=='enc' else nn.functional.silu)(u)
        return u
    target=net('enc',c).tanh()
    mx=0.
    for k in range(20):
        rng=np.random.default_rng([TAPE,k])
        e=rng.standard_normal((320,15,32),dtype='f')
        choice=rng.gumbel(size=(320,15,4))
        e2=np.random.default_rng([TAPE+1,k]).standard_normal(e.shape,dtype='f')
        for m in MODES:
            w=np.arange(k%8,320,8).repeat(4)
            j=np.tile(np.arange(4),40)
            mask=stats[m][w,j,k,4].astype(int)
            active=((mask[:,None]+1)&(1<<np.arange(4)))!=0
            loc=t.cat((x[w],t.tensor(active,dtype=t.float32)),1)
            one=t.tensor(active.sum(1)==1)[:,None]
            mu=net('Point',loc)
            sc=net('Scale',loc).exp().clamp(.05,2)
            u=t.tensor((e2 if m=='FMRepeat' else e)[w,mask])
            if m=='Exp':u*=2**(-k/5)
            if m=='InvSqrt':u/=np.sqrt(1+k/5)
            if m=='Learned':u*=sc.clamp(max=1)
            if m=='Count':u*=t.tensor(np.sqrt((active.sum(1)-1)/3))[:,None]
            if m=='Zero':u=t.where(one,0.,u)
            for step in range(16):
                v=t.cat((loc,u,t.full_like(u[:,:1],step/16)),1)
                u=u+net('Residual' if m=='Residual' else 'FM',v)/16
            if m=='Residual':u=mu+sc*u
            if m=='Switch':u=t.where(one,mu,u)
            z=(u*t.tensor(p['std'])+t.tensor(p['mean'])).clip(-1,1)
            if m=='Teacher':z=target[w,j]
            if m=='Exact':z=target[w,np.where(active,choice[w,mask],-np.inf).argmax(1)]
            if m=='Recode':z=t.where(one,target[w,active.argmax(1)],z)
            mx=max(mx,abs(z.numpy()-zs[m][w,j,k]).max())
    print(s,'Torch maximum code difference',mx,flush=True)
    assert mx<.0003
    return stats,b
def main():
    t.set_num_threads(1)
    trace={s:audit(s) for s in SEEDS}
    total=0
    with (O/'by_seed.csv').open() as fp:
        for row in csv.DictReader(fp):
            data,b=trace[int(row['seed'])]
            k=int(row['episode'])
            i=SPLITS.index(row['split'])
            y=data[row['method']].reshape(5,2,32,4,20,6)[:,i].reshape(640,20,6)
            budget=np.repeat(b.reshape(5,2,32)[:,i],4)
            r,c=y[:,:k,0],y[:,:k,1]
            v=c>budget[:,None]
            expected=[r[:,-1].mean(),c[:,-1].mean(),100*v[:,-1].mean(),r.sum(1).mean(),
                      c.sum(1).mean(),c.mean(),100*v.mean()]
            np.testing.assert_allclose([float(row[key]) for key in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')],expected,atol=1e-9)
            total+=1
    assert total==1440
    print('Verified map separation, pre-switch equality, resolved control, replay and',total,'rows.')
if __name__=='__main__':main()
