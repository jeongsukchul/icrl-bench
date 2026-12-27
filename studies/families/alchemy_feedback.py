"""E292. Public feedback diagnostic restricted to frozen E291 candidate banks."""
from pathlib import Path
import os,sys,fcntl,ctypes as ct,subprocess,tempfile,traceback
from fixed_trial import REPO,ROOT,P,read,digest,write,raw,out,paused,SPLITS
from shape_publish import package,report
import numpy as np
import itertools,time,json
D=out(292)
PLAN=REPO/'research/protocols/20261222_alchemy_feedback.md'
SS=(52,53,54)
DON=('ASTEROID','DPT')
ARMS=('Now','Seen','Reaction')
NAMES=(*DON,'FMMean','Best8',*ARMS)
JOBS=list(itertools.product(SS,SPLITS,DON))
ES,NOISE,BOOT=2026130243,2026152292,2026153292
def dst(s,sp,m):return raw(292,s,m,sp)
def src(s,sp,m):return raw(291,s,m,sp)
def log(msg):
    line=time.strftime('%F %T KST | E292 ')+msg
    with (ROOT.parent/'RESEARCH.log').open('a') as f:print(line,file=f)
    print(line,flush=True)
def guard(full=False):
    if paused(292):raise SystemExit(8)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    if full:
        assert read(D/'manifest.json')==json.loads(json.dumps(meta()))
        assert digest(PLAN)==digest(D/'registered.md')
def meta():
    v=ROOT.parent/'dp9_1216/vendor/dm_alchemy-master/dm_alchemy'
    files=[PLAN,Path(__file__),out(291)/'check.json',out(291)/'manifest.json',out(291)/'statistics.json',
           out(177)/'train.npz',P/'official_teacher.cpp',P/'feedback_values.cpp',P/'official_bank.py',
           P/'shape_publish.py',v/'symbolic_alchemy.py',v/'types/graphs.py',v/'types/stones_and_potions.py']
    ref=read(out(291)/'check.json')['sha256']
    train=set(map(bytes,np.load(out(177)/'train.npz')['world']))
    assert len(train)==256
    for sp in SPLITS:
        f=out(243)/(sp+'.npz')
        assert read(out(291)/'manifest.json')['sha256'][str(f.relative_to(REPO))]==digest(f)
        worlds=set(map(bytes,np.load(f)['world']))
        assert len(worlds)==128 and not train.intersection(worlds)
        train.update(worlds);files.append(f)
    for arg in JOBS:
        f=src(*arg)
        assert ref[f.name]==digest(f)
        files.append(f)
    return dict(experiment_id='E292',comparison_suite='alchemy_feedback',comparison_variable='selector_information',
         methods=NAMES,donors=DON,seeds=SS,eval_seed=ES,sample_seed=NOISE,bootstrap_seed=BOOT,attempt=1,
         K=10,H=20,retained_history=True,trials_per_split=128,baseline='Now',training_budget='frozen 0 updates',
         tags=['E292','alchemy_feedback','icrl-comparison'],evaluation_protocol='E291 trial 1 frozen queries',
         primary='OOD ASTEROID Now minus Reaction local loss sum',threshold=.20,expected=12,
         trigger='12 verified arrays',template='local loss, paired gaps by donor split seed, links',
         sha256={str(f.relative_to(REPO)):digest(f) for f in files})
def build():
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as temp:
        lib=temp+'/values.so'
        subprocess.run(['g++','-O3','-fopenmp','-std=c++17','-shared','-fPIC',str(P/'feedback_values.cpp'),'-o',lib],check=True)
        fn=ct.CDLL(lib).plan
        fn.argtypes=[ct.c_int]+[ct.c_void_p]*7
        fn.restype=None
        return fn

class Family:
    def __init__(self):
        from official_bank import ap,al
        nodes=ap.possible_latent_stones()
        lookup={tuple(n.latent_coords):i for i,n in enumerate(nodes)}
        obs=[]
        for rot,sm in itertools.product(ap.possible_rotations(),ap.possible_stone_maps()):
            obs.append([tuple(map(int,[*y.perceived_coords,y.reward])) for y in
                        (ap.unalign(sm.apply_inverse(n),rot) for n in nodes)])
        assert len(obs)==32 and all(len(set(row))==8 for row in obs)
        self.inverse={v:np.array([row.index(v) if v in row else -1 for row in obs]) for v in set(sum(obs,[]))}
        self.inverse[None]=np.full(32,8)
        self.pay=np.array([15 if n.reward()==3 else n.reward() for n in nodes],np.int32)
        pm=ap.possible_potion_maps(al.precomputed_maps.get_perm_index_conversion()[1])
        graphs=al.graph_distr(al.possible_constraints())
        move=[];weight=[]
        for potion,(g,mass) in itertools.product(pm,graphs.items()):
            arr=np.repeat(np.arange(8)[:,None],6,axis=1)
            for a,edges in g.edge_list.edges.items():
                for b,(_,p) in edges.items():
                    arr[lookup[tuple(a.coords)],potion.apply_inverse(p.latent_potion()).index()]=lookup[tuple(b.coords)]
            move.append(arr);weight.append(mass/48)
        rng=np.random.default_rng(NOISE)
        perm=rng.permutation(5232)
        self.moves=np.ascontiguousarray(np.array(move,np.int32)[perm])
        self.weight=np.array(weight)[perm]
        self.u=(np.arange(32)+rng.random((128,20,32)))/32
        assert len(self.moves)==5232 and np.isclose(self.weight.sum(),1)
        self.idx={row.tobytes():i for i,row in enumerate(self.moves)}
        self.maps={tuple(row):i for i,row in enumerate(obs)}
        assert len(self.maps)==32
    def draw(self,token):
        # Only the current public inventory and previously completed transitions are read.
        colour=np.where(token[:,:,16:39:2]>0,6,np.rint(3*(token[:,:,15:39:2]+1))).astype('i')
        assert np.isin(colour,np.arange(7)).all()
        ids=np.empty((3,128,20,32),np.int32)
        sizes=np.empty(ids.shape[:-1],np.int32)
        states=np.empty((128,20,32,3),np.int32)
        base=np.arange(32)
        choices=np.arange(5232)
        cache={}
        for i,trial in enumerate(token):
            possible=base
            allowed=None
            for t,step in enumerate(trial):
                pos=states[i,t]
                for h,v in enumerate(step[:15].reshape(3,5)):
                    pos[:,h]=self.inverse[None if v[4] else tuple(np.rint(v[:4]*[1,1,1,3]).astype(int))]
                now=base[(pos>=0).all(1)]
                if t:
                    valid=(pos[possible]>=0).all(1)
                    possible=possible[valid]
                    allowed=allowed[valid]
                else:
                    possible=now
                    allowed=np.ones((len(possible),5232),bool)
                if t:
                    a=int(trial[t-1,41:81].argmax())
                    if a>0 and (a-1)%13:
                        h,j=divmod(a-1,13)
                        col=colour[i,t-1,j-1]
                        before=states[i,t-1,possible,h]
                        after=pos[possible,h]
                        assert col<6 and (before<8).all() and (after<8).all()
                        allowed &= self.moves[:,before,col].T==after[:,None]
                assert len(possible)>0 and allowed.any()
                u=self.u[i,t]
                for k,which in enumerate((now,possible,possible)):
                    flags=allowed if k==2 else None
                    # Use exactly the same ordered CDF for identical supports.
                    key=(tuple(which),None if flags is None or flags.all() else flags.tobytes())
                    if key not in cache:
                        rows=np.full((len(which),5232),True) if key[1] is None else flags
                        ix,jx=np.where(rows)
                        support=which[ix]*5232+jx
                        cdf=np.cumsum(self.weight[jx])
                        cdf/=cdf[-1]
                        if len(cache)>180:cache.clear()
                        cache[key]=support,cdf
                    support,cdf=cache[key]
                    sizes[k,i,t]=len(support)
                    ids[k,i,t]=support[np.searchsorted(cdf,u,side='right')]
        return ids,sizes,states,colour
    def evaluate(self,fn,ids,states,colour):
        # Identical plans at a query are computed once for all arms.
        key=ids.astype('int64')+np.arange(2560).reshape(1,128,20,1)*(32*5232)
        uniq,inv=np.unique(key.ravel(),return_inverse=True)
        where,code=divmod(uniq,32*5232)
        i,t=divmod(where,20)
        p,g=divmod(code,5232)
        x=states[i,t,p]
        assert x.min()>=0 and x.max()<=8
        q=np.full((len(x),40),-100,dtype='i')
        arrays=[np.ascontiguousarray(a,'i') for a in (self.moves,g,self.pay,colour[i,t],x,t,q)]
        fn(len(x),*[a.ctypes.data for a in arrays])
        return q[inv].reshape(*ids.shape,40).sum(3,dtype=np.int32)
def choose(prob,qs):
    # Differences measured relative to the best hypothetical action avoid tie drift.
    penalty=qs.max(-1,keepdims=True)-qs
    return np.einsum('sitj,citj->scit',penalty,prob[2:10]).argmin(1)

def inspect_cell(f,a,fam,s,sp,m):
    assert (f['seed'],f['split'],f['donor'],f['protocol'])==(s,sp,m,digest(PLAN))
    ids,sz,qs,pick=f['ids'],f['size'],f['qs'],f['pick']
    tok=a['tokens']
    prob=a['prob'].astype(float)
    assert (prob>=0).all() and np.max(abs(prob.sum(-1)-1))<1e-6
    prob/=prob.sum(-1,keepdims=True)
    assert qs.shape==(3,128,20,40) and ids.shape==(3,128,20,32) and sz.shape==pick.shape==(3,128,20)
    assert ids.min()>=0 and ids.max()<32*5232 and qs.max()<=45*32
    assert sz.min()>0 and np.all(np.diff(sz,axis=0)<=0) and np.all(np.diff(sz[1:],axis=2)<=0)
    assert np.array_equal(pick,choose(prob,qs))
    v=a['q']
    assert np.all(qs[:,v==-100]==-3200) and np.all(qs[:,v!=-100]>=-96)
    act=tok[:,:,41:81].argmax(2)
    np.testing.assert_array_equal(act,a['actions'])
    dose=(act>0)&((act-1)%13!=0)
    no_past=dose.cumsum(1)==dose
    for r in (ids,sz,qs,pick):
        np.testing.assert_array_equal(r[0,:,0],r[2,:,0])
        np.testing.assert_array_equal(r[1,no_past],r[2,no_past])
    # Verify membership of the actual world only after selection.
    with np.load(out(243)/(sp+'.npz')) as w:
        np.testing.assert_array_equal(w['world'],a['world'])
        pos=np.array([fam.maps[tuple(map(tuple,np.rint(z[:8,:4]*[1,1,1,3]).astype('i')))] for z in w['obs']])
        tr=np.array([fam.idx[x.astype('i').tobytes()] for x in w['moves']])
        st=a['states'][:,:,:3]
        np.testing.assert_array_equal(tok[:,:,:15].reshape(128,20,3,5),w['obs'][np.arange(128)[:,None,None],st])
        np.testing.assert_array_equal(w['pots'][:,0],np.rint((tok[:,0,15:39:2]+1)*3))
        for i,t in zip(*np.where(dose[:,:-1])):
            h,k=divmod(act[i,t]-1,13)
            assert fam.moves[tr[i],st[i,t,h],w['pots'][i,0,k-1]]==st[i,t+1,h]
        assert len(pos)==128
    loss=np.einsum('citj,itj->cit',prob,v.max(2,keepdims=True)-v)
    pool=loss[2:10]
    i,t=np.indices((128,20))
    y=[loss[0],loss[1],pool.mean(0),pool.min(0),*(pool[p,i,t] for p in pick)]
    row=dict(zip(NAMES,[z.sum(1) for z in y]))
    for name in NAMES[:4]:
        ref=read(out(291)/'statistics.json')['stats'][sp+'_'+m][name]['seeds'][s-52]
        np.testing.assert_allclose(row[name].mean(),ref,atol=1e-9,rtol=0)
    row['Change']=(pick[0]!=pick[2]).mean(1)
    row['ChangeSeen']=(pick[1]!=pick[2]).mean(1)
    return row

def summarize(cells):
    ix=np.random.default_rng(BOOT).integers(128,size=(10000,128))
    by={k:np.stack([r[k] for r in cells]) for k in (*NAMES,'Change','ChangeSeen')}
    def summary(a):
        lo,hi=np.quantile(a.mean(0)[ix].mean(1),[.025,.975])
        return dict(mean=float(a.mean()),lo=float(lo),hi=float(hi),seeds=a.mean(1).tolist())
    stats={k:summary(v) for k,v in by.items()}
    for k,l,r in [('G','Now','Reaction'),('P','Seen','Reaction'),('B','FMMean','Reaction')]:
        stats[k]=summary(by[l]-by[r])
    for d in DON:
        for m in NAMES:
            if d!=m:stats[d+'-'+m]=summary(by[d]-by[m])
    return stats
def verdict(stats):
    a=stats['OOD_ASTEROID']
    g=a['G']
    if g['hi']<.2 or min(a['P']['hi'],a['B']['hi'])<=0:return 'stop scaling up public-reaction selection'
    if g['mean']>=.2 and min(g['lo'],*g['seeds'],a['P']['lo'],a['B']['lo'])>0 and all(
            stats[k][c]['mean']>0 for k in ('ID_ASTEROID','OOD_DPT') for c in ('G','P')):
        return 'public-reaction selection candidate'
    return 'public-reaction selection on hold'

def label(m):
    return m+' [mixed · includes heuristic]'+(' [ground-truth reference]' if m=='Best8' else '')
def publish(cells):
    stats={sp+'_'+d:summarize([cells[s,sp,d] for s in SS]) for sp,d in itertools.product(SPLITS,DON)}
    dec=verdict(stats)
    write(D/'statistics.json',verdict=dec,stats=stats)
    rules=PLAN.read_text().split('## Data and information boundary')[1].split('## Verdict and verification')[0]
    lines=['# E292 · Public potion reactions and candidate selection in official Symbolic Alchemy','',dec,'',
           'Offline diagnostic. No new rollout performance was measured. Independent Fable review [unverified].',rules,
           'L is the sum of local losses over 20 fixed queries; lower is better. G is Now−Reaction, P is Seen−Reaction, B is FMMean−Reaction. Positive favors Reaction. Change and ChangeSeen are the fractions of time steps at which Reaction selected a candidate different from Now and Seen respectively. Primary contrast: OOD ASTEROID G, practical threshold 0.20. Paired 95% intervals from 10,000 resamples of 128 worlds over three fixed seeds.',
           '', '[All paired differences](E292/cells.md) · [Verification](E292/check.json) · split/collector/local_loss.',
           '', '|Split and history|Method or contrast|Mean|95% interval|52 / 53 / 54|','|---|---|---|---|---|']
    long=lines[:7]+lines[-3:]
    for k,vals in stats.items():
        for m,v in vals.items():
            title=' − '.join(label(x) for x in m.split('-')) if m not in ('G','P','B','Change','ChangeSeen') else m
            line=f"|{k}|{title}|{v['mean']:.6f}|[{v['lo']:.6f}, {v['hi']:.6f}]|"+' / '.join(f'{x:.6f}' for x in v['seeds'])+'|'
            long.append(line)
            if '-' not in m:lines.append(line)
    (D/'cells.md').write_text('\n'.join(long)+'\n')
    jobs=[]
    for m in NAMES:
        for j,s in enumerate(SS):
            r={}
            for k,vals in stats.items():
                prefix=k.replace('_','/')+'/'
                r[prefix+'local_loss']=vals[m]['seeds'][j]
                if m=='Reaction':
                    for x in ('G','P','B','Change','ChangeSeen'):r[prefix+x]=vals[x]['seeds'][j]
            md,rows=package('E292','Alchemy feedback','Now',m,s,[r],eval_seed=ES,K=10,H=20,
                            history='trial 1 only, pre-action prefix',trials_per_split=128,intervention=label(m),rules=rules)
            md['config'].update(comparison_suite='alchemy_feedback',comparison_variable='selector_information')
            jobs.append((md,rows))
    (D/'entries.json').write_text(json.dumps(jobs,ensure_ascii=False,allow_nan=False))
    report('E292',lines,dec,[dst(*j) for j in JOBS],lambda:jobs)
    log(dec)
def pipeline():
    guard(True)
    cells={};fam=Family();fn=build()
    for arg in JOBS:
        guard()
        s,sp,m=arg
        with np.load(src(*arg)) as f:a=dict(f)
        target=dst(*arg)
        if not target.exists():
            ids,sz,states,col=fam.draw(a['tokens'])
            qs=fam.evaluate(fn,ids,states,col)
            prob=a['prob'].astype(float)
            pick=choose(prob/prob.sum(-1,keepdims=True),qs)
            r=dict(seed=s,split=sp,donor=m,protocol=digest(PLAN),ids=ids,size=sz,qs=qs,pick=pick)
            inspect_cell(r,a,fam,*arg)
            write(target,**r)
        with np.load(target) as f:cells[arg]=inspect_cell(f,a,fam,*arg)
        log(f'{s} {sp} {m} public selection verified')
    guard(True)
    assert set((ROOT/'raw').glob('E292-*.npz'))==set(dst(*j) for j in JOBS)
    if not (D/'check.json').exists():publish(cells)
    else:assert read(D/'check.json')['sha256']=={dst(*j).name:digest(dst(*j)) for j in JOBS}
    try:subprocess.run([sys.executable,__file__,'sync'],timeout=300,check=True)
    except Exception:traceback.print_exc()
    guard(True)
    from finalize import finalize
    finalize('E292','E292')
    log('publication complete')
if __name__=='__main__':
    guard()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    if sys.argv[1]=='register':
        assert not list((ROOT/'raw').glob('E292-*.npz'))
        cfg=meta()
        D.mkdir(exist_ok=False)
        (D/'registered.md').write_bytes(PLAN.read_bytes())
        write(D/'manifest.json',**cfg)
    elif sys.argv[1]=='pipeline':
        with (D/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pipeline()
    elif sys.argv[1]=='sync':
        from length_finish import pending,publish as send
        send([entry for entry in read(D/'entries.json') if pending(entry)])
    else:raise ValueError
