"""E01. Identical executable and lane count for closed-loop and fixed-code replay."""
from rollout import *

NAMES = A + ('nearest_true',)
LANES = 4*N
ONLINE = 2*N

def compiled(p, cfg):
    rows = j.arange(LANES)
    ii = j.arange(ONLINE)
    @jax.jit
    def run(ctrl, model, x, b, q, eps, ids, table, preset, live):
        x,b,q=[repeat(v,4) for v in (x,b,q)]
        home,state=p.start(x,b,q)
        def tick(carry,t):
            s,prev,e,cache,book,idx=carry
            ep=j.minimum(s.episode,K-1)
            def update(data):
                cache,book,idx=data
                d=jax.tree.map(lambda a:a[:ONLINE],s)
                frame=p.frame(d,b[:ONLINE],prev)
                h,cache=net.cached_sequence(model['params']['encoder'],model['spectral'],model['stats']['norm'],frame,cache,t)
                first=(d.step==0)&(d.episode<K)
                k=ep[:ONLINE]
                def refresh(data):
                    act,nn=data
                    z=proposal(model,j.concatenate((h,p.evidence_features(e)),-1),ids[ii%N,k])
                    match=j.argmin(j.sum(table**2,1)[None]-2*(z@table.T),1)
                    act=act.at[ii,k].set(j.where(first[:,None],z,act[ii,k]))
                    nn=nn.at[ii,k].set(j.where(first,match,nn[ii,k]))
                    return act,nn
                book,idx=jax.lax.cond(first.any(),refresh,lambda v:v,(book,idx))
                z=j.where((ii<N)[:,None],book[ii,k],table[idx[ii,k]])
                return cache,book,idx,z
            fixed=preset[rows,ep]
            cache,book,idx,z=jax.lax.cond(live,update,lambda d:(*d,fixed[:ONLINE]),(cache,book,idx))
            z=j.concatenate((z,fixed[ONLINE:]))
            pub=p.public(s,b)
            mu,ls=T.action_from_code(ctrl,pub,z,cfg)
            action=j.tanh(mu+j.exp(ls)*eps[rows%N,ep,j.minimum(s.step,H-1)])
            nxt,ev=p.step(s,home,x,b,action)
            first_two=jax.tree.map(lambda a:a[:ONLINE],ev)
            feedback=p.feedback(first_two)
            e=p.evidence_update(e,first_two)
            info=(ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(action).all(-1))
            # Trace the two branches whose replay we check. Same first-episode inputs
            # for the projected branch, same whole trial for the unprojected sample.
            state_at=(pub[:ONLINE,12:14],z[:ONLINE,:2],action[:ONLINE])
            return (nxt,feedback,e,cache,book,idx),(info,j.concatenate(state_at,-1))
        init=(state,p.initial_feedback(ONLINE),p.evidence_start(ONLINE),net.init_cache(ONLINE,K*H+1),
              j.zeros((ONLINE,K,32),j.float32),j.full((ONLINE,K),-1,j.int32))
        final,(info,debug)=jax.lax.scan(tick,init,j.arange(K*H))
        return final[-2],final[-1],info,debug
    return run

def evaluate(s):
    assert jax.default_backend()=='gpu'
    p=Protocol('darkpoint',K,H)
    active=None
    layouts=bank()
    def spread(z):
        return j.broadcast_to(z[:,None,:],(N,K,32))
    for tag in ('goal','raw'):
        d=OUT/f'{tag}_{s}'
        d.mkdir(exist_ok=True)
        ctrl,model,cfg,tc,ac=checkpoints(tag,s)
        if active is None:
            active=compiled(p,cfg)
            first_cfg=cfg
        assert cfg.width==first_cfg.width and cfg.code_size==first_cfg.code_size
        table=codes(ctrl,cfg,layouts,tag)
        for sp in SPLITS:
            path=d/f'{sp}.npz'
            if path.is_file():
                with np.load(path) as old:
                    assert old['source']==sha(__file__) and old['eval_seed']==ES
                continue
            x,b,q,eps,ids,blind=draws(p,sp)
            truth=codes(ctrl,cfg,x,tag)
            oracle_idx=j.argmin(j.sum(table**2,1)[None]-2*(truth@table.T),1)
            prior0=spread(table[blind[:,0]])
            priorK=table[blind]
            common=(ctrl,model,x,b,q,eps,ids,table)
            note(s,tag,sp,'live')
            book,nn,tr,dbg=active(*common,j.concatenate((prior0,priorK,prior0,priorK)),j.array(True))
            y=aggregate(tr)
            assert (np.asarray(nn)>=0).all() and np.isfinite(book).all()
            np.testing.assert_array_equal(book[:N,0],book[N:,0])
            np.testing.assert_array_equal(nn[:N,0],nn[N:,0])
            np.testing.assert_array_equal(y[:,2,:,0],y[:,3,:,0])
            note(s,tag,sp,'replay')
            preset=j.concatenate((book[:N],table[nn[:N]],spread(truth),spread(table[oracle_idx])))
            _,_,tr2,dbg2=active(*common,preset,j.array(False))
            z=aggregate(tr2)
            mask=np.asarray(tr[1][:,:ONLINE]) & ((np.arange(ONLINE)<N)[None,:] | (np.asarray(tr[0][:,:ONLINE])==0))
            a,bb=map(np.asarray,(dbg,dbg2))
            mismatch=(a!=bb).any(-1)&mask
            if mismatch.any():
                t,i=np.argwhere(mismatch)[0]
                note('First replay difference, step/lane and position,code prefix,action',t,i,a[t,i],bb[t,i])
                save(d/f'failed_{sp}.npz',lane=i,t=t,live=a[:,i],replay=bb[:,i])
                raise RuntimeError('First-step or sample replay mismatch')
            np.testing.assert_array_equal(y[:,0],z[:,0])
            np.testing.assert_array_equal(y[:,1,:,0],z[:,1,:,0])
            v=np.concatenate((y,z[:,[2,1,0,3]]),1)
            note(s,tag,sp,'replay exact',int(mask.sum()))
            store(path,NAMES,v,x,b,q,proposals=book.reshape(2,N,K,32),nearest=nn.reshape(2,N,K),
                  bank_codes=table,bank_layouts=layouts,true_code=truth,true_nearest=oracle_idx,blind=blind,ids=ids,
                  teacher_sha=tc,adapter_sha=ac,source=sha(__file__),common_source=sha(ROOT/'rollout.py'),checked_steps=mask.sum())
    note('complete',s)
if __name__=='__main__':evaluate(int(sys.argv[1]))
