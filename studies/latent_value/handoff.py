"""E18. Cross the estimator that produced the history with the one using it."""
import sys

import jax
import jax.numpy as j
import numpy as np

from paths import I, ES, SPLITS, SEEDS, raw, read, save, sha
from rollout import (Protocol, K, H, N, T, net, samples, decode, restored,
                     aggregate, codes, key, note)
from fit import teacher

ARMS = ('GG', 'GF', 'FG', 'FF')
KINDS = ('gaussian', 'fm')
EVAL = ES['E18']
CUT = 5


def agents(seed):
    controller, settings, digest = teacher(seed)
    folder = I/'out'/f'inference_{seed}'
    meta = read(folder/'trained.json')
    pair = []
    for kind in KINDS:
        path = folder/kind/'models'/kind/'model.msgpack'
        record = meta[kind]
        assert record['sha256'] == sha(path) and record['teacher_sha256'] == digest
        assert record['updates'] == 813 and record['sampled_transitions'] == 8014774
        pair.append(restored(path))
    jax.tree.map(np.testing.assert_array_equal, pair[0]['stats'], pair[1]['stats'])
    stack = lambda a,b: j.stack((a,b))
    models = (jax.tree.map(stack, *(m['params']['encoder'] for m in pair)),
              jax.tree.map(stack, *(m['spectral'] for m in pair)),
              pair[0]['stats'], [m['params']['head'] for m in pair])
    return controller, settings, models, digest, [meta[k]['sha256'] for k in KINDS]


def compiled(p, cfg):
    rows = j.arange(N)
    cached = jax.vmap(net.cached_sequence, in_axes=(0,0,None,None,0,None))

    @jax.jit
    def run(ctrl, models, x, b, q, eps, noise, first, second):
        encoders, spectral, stats, heads = models
        home, state = p.start(x,b,q)
        cache = jax.tree.map(lambda a: j.stack((a,a)), net.init_cache(N,K*H+1))
        init = (state, p.initial_feedback(N), p.evidence_start(N), cache,
                j.zeros((N,K,2,32)), j.zeros((N,K),j.int32))
        def step(carry,t):
            s, prev, evidence, cache, book, counts = carry
            ep = j.minimum(s.episode,K-1)
            start = (s.episode<K) & (s.step==0)
            # Both estimators receive precisely the executed trajectory.
            h,cache = cached(encoders,spectral,stats['norm'],p.frame(s,b,prev),cache,t)

            def refresh(z):
                obs = p.evidence_features(evidence)
                w = noise[rows,ep,None,:]
                pair = []
                for i,kind in enumerate(KINDS):
                    cond = j.concatenate((h[i],obs),-1)
                    pred = samples(dict(head=heads[i]),kind,cond,w,16)[:,0]
                    pair.append(decode(pred,stats)[0])
                updated = j.where(start[:,None,None],j.stack(pair,1),z[rows,ep])
                return z.at[rows,ep].set(updated)

            book = jax.lax.cond(start.any(),refresh,lambda z:z,book)
            counts = counts.at[rows,ep].add(start.astype(j.int32))
            active = j.where(ep<CUT,first,second)
            z = book[rows,ep,active]
            mu,ls = T.action_from_code(ctrl,p.public(s,b),z,cfg)
            action = j.tanh(mu+j.exp(ls)*eps[rows,ep,j.minimum(s.step,H-1)])
            nxt,ev = p.step(s,home,x,b,action)
            trace = (ep,ev.valid,ev.reward,ev.cost,ev.ended,j.isfinite(action).all(-1))
            return (nxt,p.feedback(ev),p.evidence_update(evidence,ev),cache,book,counts),trace
        last,trace = jax.lax.scan(step,init,j.arange(K*H))
        return last[-2],last[-1],trace
    return run


def evaluate(seed):
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    assert (N,K,H)==(256,20,75) and seed in SEEDS['E18']
    ctrl,cfg,models,teacher_sha,adapter_sha = agents(seed)
    proto = Protocol('darkpoint',K,H)
    play = compiled(proto,cfg)
    reference_errors = []
    if seed == 42:
        # Only first-episode predictions have guaranteed matching inputs across backends.
        old = 2026121911
        x,b,q = map(j.asarray,proto.scenarios(old,101,N,'ID'))
        eps = jax.random.normal(jax.random.split(key(old,201),3)[2],(N,K,H,2))
        noise = jax.random.normal(key(old,504),(N,K,32))
        with np.load(I/'out'/'inference_42'/'ID.npz') as reference:
            assert int(reference['eval_seed']) == old
            np.testing.assert_array_equal(x,reference['layouts'])
            np.testing.assert_allclose(noise,reference['residual'],atol=1e-5)
            for i,idx in enumerate((0,3)):
                note('E05 harness check',KINDS[i])
                book,_,trace = play(ctrl,models,x,b,q,eps,noise,i,i)
                err = np.asarray(book)[:,:,i]-reference['proposals'][idx]
                observed = aggregate(trace)[:,0]
                matches = (observed == np.stack([reference[k][idx] for k in ('reward','cost','length')])).all(0)
                reference_errors.append([np.abs(err[:,0]).max(),np.mean(err[:,0]**2),matches.mean(),matches.all(1).mean()])
                note('E05 check',reference_errors[-1])
                assert reference_errors[-1][0] < .01 and reference_errors[-1][1] <= 1e-6
    for stream,split in enumerate(SPLITS):
        path = raw('E18',seed,split)
        if path.exists():
            with np.load(path) as f:
                assert f['source']==sha(__file__) and f['eval_seed']==EVAL
            continue
        x,b,q = map(j.asarray,proto.scenarios(EVAL,101+stream,N,split))
        _,_,ak = jax.random.split(key(EVAL,201+stream),3)
        eps = jax.random.normal(ak,(N,K,H,2))
        noise = jax.random.normal(key(EVAL,504+stream),(N,K,32))

        def measure(arm):
            note('start',seed,split,arm)
            book,counts,trace = play(ctrl,models,x,b,q,eps,noise,*[int(a=='F') for a in arm])
            y = aggregate(trace)[:,0]
            assert np.isfinite(book).all() and (np.asarray(counts)==1).all()
            note('finished',seed,split,arm)
            return y,np.asarray(book)

        runs = [measure(arm) for arm in ARMS]
        aa = seed==42 and split=='ID'
        if aa:
            for a,b0 in zip(runs[0],measure('GG')):
                np.testing.assert_array_equal(a,b0)
        y,proposals = map(np.stack,zip(*runs))
        for i in (0,2):
            np.testing.assert_array_equal(y[i,...,:CUT],y[i+1,...,:CUT])
            np.testing.assert_array_equal(proposals[i,:,:CUT+1],proposals[i+1,:,:CUT+1])
        save(path,methods=ARMS,seed=seed,split=split,eval_seed=EVAL,K=K,H=H,cut=CUT,
             layouts=x,budgets=b,seeds=q,reward=y[:,0],cost=y[:,1],length=y[:,2],
             proposals=proposals,true_code=codes(ctrl,cfg,x,'goal'),residual=noise,action_noise=eps,
             teacher_sha=teacher_sha,adapter_sha=adapter_sha,source=sha(__file__),aa=aa,reference=reference_errors)
        note('saved',path)


if __name__=='__main__':
    evaluate(int(sys.argv[1]))
