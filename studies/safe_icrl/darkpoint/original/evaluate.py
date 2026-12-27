"""Evaluate one 30M actor using the same n=256 scenarios, actions and readout noise."""
from pathlib import Path
import json,sys,time
import numpy as np
import jax,jax.numpy as j
from icrl_bench.artifacts import restored,sha
from icrl_bench.envs.crax.scenarios import scenario_fingerprint
from icrl_bench.pipelines import crax_posterior as p
from icrl_bench.context.estimators.native_direct_z import samples,decode
from icrl_bench.learners.scared import model as net
jax.config.update('jax_default_matmul_precision','highest')
net.configure_paper_model()
cfg=json.load(open('protocol.json'))
N,H,K=cfg['worlds'],cfg['H'],cfg['K']
off=['history_only','zero','point','sample8','mean','episode','switch8','switch_episode','eps_episode']
def read(folder,method,seed,archive):
    if method=='scared' and seed==42:
        folder=Path('../../../fast/vanilla_64/scared')
        f=json.load(open(folder/'milestone-30M.json'))
    else:f=json.load(open(folder/'complete.json'))
    spec=json.load(open(folder/'config.json'))
    weight=folder/f['checkpoint']
    assert sha(weight)==f['checkpoint_sha256'] and f['completed']
    assert spec['seed']==seed and spec['replay_trials']==4096 and spec['worlds']==64 and spec['round_steps']==65536
    vanilla=method=='scared'
    if not archive:assert spec['learner_profile']=='blackwell'
    if vanilla:
        assert spec['target_utd']==64 and spec['learner_settings']['context_size']==0 and spec['teacher_transitions']==0
        assert spec['learner_initialization']=='random'
        if seed==42:assert f['checkpoint_sha256']=='8d28fd8421450c6639b5ab20c0d4dd858453bb2b2bc203545f1b42d1759f00cc'
    else:
        assert spec['teacher_sha256']==cfg['teacher'] and spec['archive_sha256']==cfg['archive']
        assert spec['latent_input']==method and spec['utd']==64 and spec['actor_critic_input_width']==96
        assert spec['settings'].get('public_size',0)==0 and spec['transformer_layers']==4
        assert not spec['treatment'].get('explicit',False)
        assert spec['hold']==8 and spec['noise_seed']==cfg['bank_seed'] and spec['particles']==16
    assert f['steps']==(30000000 if vanilla else 27000600)
    assert 0<=f['sampled_transitions']-64*f['steps']<=32*K*H
    full=restored(weight)
    state=full['0']
    actor={k:state[k] for k in ('params','spectral','input_norm')}
    adapter=None
    if method not in ['scared','history']:
        key='fm' if method.startswith('fm_') else method
        path={'fm':Path('../../../preparation/models/fm'),'point':Path('models/rma_event'),'gaussian':Path('models/gaussian')}[key]/'model.msgpack'
        assert sha(path)==spec['adapter_sha256']==cfg['adapters'][key]
        adapter=restored(path)
    return actor,adapter,f['checkpoint_sha256']

def build(proto,method):
    active=method not in ['history','scared']
    estimator={'point':'nominal','gaussian':'gaussian'}.get(method,'fm')
    half=jax.random.normal(jax.random.PRNGKey(cfg['bank_seed']),(8,32))
    bank=j.concatenate([half,-half])
    @jax.jit
    def run(actor,model,layout,budget,seeds,key,mode):
        select,_,ak=jax.random.split(key,3)
        rng=jax.random.normal(ak,(N,K,H,2))
        choices=jax.random.randint(select,(N,K,(H+7)//8),0,16)
        home,state=proto.start(layout,budget,seeds)
        def step(carry,time_index):
            s,f,e,ac,cache,prev,seen=carry
            frame=proto.frame(s,budget,f)
            obs=proto.evidence_features(e)
            af=p.scared_frame(frame,obs,proto.action)
            hidden,ac=net.cached_sequence(actor['params'],actor['spectral'],actor['input_norm'],af,ac,time_index)
            ep=j.minimum(s.episode,K-1);st=j.minimum(s.step,H-1)
            z=prev
            if active:
                stats=model['stats']
                h,cache=net.cached_sequence(model['params']['encoder'],model['spectral'],stats['norm'],frame,cache,time_index)
                condition=j.concatenate((h,obs),axis=-1)
                use_mean=(mode==4)|(((mode==6)|(mode==7))&seen)
                once=(mode==5)|((mode==7)&~seen)
                refresh=(s.episode<K)&j.where(once,st==0,st%8==0)
                idx=choices[j.arange(N),ep,j.where(mode==8,0,st//8)]
                def compute():
                    raw=samples(model['params'],estimator,condition,j.broadcast_to(bank,(N,16,32)),cfg['nfe'])
                    decoded=decode(raw,stats)[0]
                    value=j.where(use_mean[:,None],decoded.mean(1),decoded[j.arange(N),idx])
                    return j.where(refresh[:,None],(value-stats['z_mean'])/stats['z_std'],prev)
                z=jax.lax.cond(refresh.any(),compute,lambda:prev)
            features=hidden if method=='scared' else j.concatenate((hidden,z),axis=-1)
            mu,ls=net.actor_distribution(actor['params'],'actor',features,primary=True)
            action=j.tanh(mu+j.exp(ls)*rng[j.arange(N),ep,st])
            nxt,ev=proto.step(s,home,layout,budget,action)
            hit=ev.valid&(ev.reward>0)
            ok=j.isfinite(z).all()&j.isfinite(action).all()&j.all(~hit|ev.ended)
            return (nxt,proto.feedback(ev),proto.evidence_update(e,ev),ac,cache,z,seen|hit),(ep,ev.valid,hit,ev.cost,ev.ended,ok)
        init=(state,proto.initial_feedback(N),proto.evidence_start(N),net.init_cache(N,proto.T+1),
              net.init_cache(N,proto.T+1) if active else None,j.zeros((N,32)),j.zeros(N,bool))
        return jax.lax.scan(step,init,j.arange(proto.T))[1]
    return run
def summarize(trace):
    ep,valid,hit,cost,end,ok=map(np.asarray,trace)
    assert ok.all() and (end.sum(0)==K).all() and np.isfinite(cost).all()
    def sum_ep(x):
        y=np.zeros((N,K))
        np.add.at(y,(np.arange(N)[None,:],ep),np.where(valid,x,0))
        return y
    r,c,l=map(sum_ep,[hit,cost,valid])
    assert np.isin(r,[0,1]).all() and ((l>=1)&(l<=H)).all() and (l[r==0]==H).all()
    return r,c,l

def main(job,seed):
    assert len(jax.devices())==1 and jax.default_backend()=='gpu'
    old=job.startswith('prior_')
    name=job.removeprefix('prior_')
    dest=Path('eval')/f'{job}_{seed}.npz'
    folder=Path('prior' if old else 'training')/f'seed_{seed}'/name
    actor,adapter,checksum=read(folder,name,seed,old)
    proto=p.Protocol('darkpoint',K,H)
    run=build(proto,name)
    modes=cfg['methods'][name]
    data={}
    for sp,stream in [('ID',101),('OOD',102)]:
        es=cfg['eval_seed']; scen=proto.scenarios(es,stream,N,sp)
        data[sp+'_scenario']=scenario_fingerprint(*scen)
        for k,value in zip(['layout','budgets','seeds'],scen):data[sp+'_'+k]=np.asarray(value)
        for mode in modes:
            t=time.monotonic()
            values=summarize(run(actor,adapter,*scen,p.key(es,stream+100),j.int32(off.index(mode))))
            for metric,value in zip(['reward','cost','length'],values):
                data[sp+'_'+mode+'_'+metric]=value
            print(sp,job,seed,mode,'seconds',round(time.monotonic()-t,1),flush=True)
        if name.startswith('fm_'):
            for base,sw in [('sample8','switch8'),('episode','switch_episode')]:
                r=data[sp+'_'+base+'_reward']
                pre=np.cumsum(r,axis=1)==r
                for m in ['reward','cost','length']:
                    np.testing.assert_array_equal(data[sp+'_'+base+'_'+m][pre],data[sp+'_'+sw+'_'+m][pre])
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data,seed=seed,checkpoint=checksum,job=job,eval_seed=es,source_sha=sha(__file__),config_sha=sha('protocol.json'))
    tmp.replace(dest)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
