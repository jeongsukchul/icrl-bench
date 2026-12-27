"""Fit the E67 history-conditioned estimator on E60 prefixes, then freeze it."""
import json
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from belief_train import digest, key
from commitment import protocol
from common import ROOT, REPO, note, write


def fit(model, game, batch, seed, path, teacher):
    s = seed
    meta = path.with_suffix('.json')
    stamp = dict(teacher_sha=digest(teacher), protocol=digest(protocol('E67')),
                 architecture=digest(REPO/'studies/families/belief_transformer.py'),
                 steps=2000, kind=model.kind)
    if meta.exists():
        record = json.loads(meta.read_text())
        assert all(record[k] == v for k,v in stamp.items()) and digest(path) == record['sha']
        return serialization.msgpack_restore(path.read_bytes())

    start = time.monotonic()
    x, mask, _, y, _ = batch(key(s,99881))
    assert x.shape == (64,101,64) and y.shape == (64,64)
    w = model.init(key(s,10000),x,mask,y,key(s,10001))
    count = sum(a.size for a in jax.tree.leaves(w))
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(.001))
    state = tx.init(w)

    @jax.jit
    def block(w, state, start_step, archive):
        def step(carry, i):
            params, opt = carry
            x,mask,_,target,_ = batch(key(s,i),archive)
            loss,g = jax.value_and_grad(model.apply)(params,x,mask,target,key(s,i+30000))
            update,opt = tx.update(g,opt,params)
            return (optax.apply_updates(params,update),opt),loss
        return jax.lax.scan(step,(w,state),start_step+jnp.arange(100))

    @jax.jit
    def validation(w, archive):
        def one(i):
            k = key(s,88000+i)
            x,mask,_,target,_ = game.validation['heldout'](k,archive)
            r = jax.random.fold_in(k,97)
            loss = model.apply(w,x,mask,target,r)
            def draw(v,m):
                return model.apply(w,v,m,r,2,method=model.draw)
            z = draw(x,mask)
            mse = jnp.square(z[:,0]-target).mean()
            spread = .5*jnp.square(z[:,0]-z[:,1]).mean()
            shuffled = draw(jnp.roll(x,1,0),jnp.roll(mask,1,0))
            return jnp.stack([loss,mse,spread,jnp.square(shuffled[:,0]-target).mean()])
        return jax.lax.map(one,jnp.arange(8)).mean(0)

    logs = []
    for i in range(0,2000,100):
        if any((r/f).exists() for r in (ROOT,ROOT.parent,REPO) for f in ('STOP','PAUSE')):
            raise SystemExit(8)
        (w,state),loss = block(w,state,jnp.int32(i),game.archive)
        row = {'train/updates':i+100,'train/loss':float(loss.mean())}
        if i==0 or (i+100)%500==0:
            vals = np.asarray(validation(w,game.archive))
            row.update({'validation/'+k:float(v) for k,v in zip(
                ('loss','sample_mse','variance','shuffled_mse'),vals)})
        row['train/seconds'] = time.monotonic()-start
        assert np.isfinite(list(row.values())).all()
        logs.append(row)
        note('E67 estimator',s,model.kind,row)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(serialization.to_bytes(w))
    tmp.replace(path)
    write(meta,**stamp,sha=digest(path),parameters=count,logs=logs)
    return w
