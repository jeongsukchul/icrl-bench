"""E126. Fixed E124 histories. Teacher queries touch scores only."""
from decoder_fit import *
from vae_probe import dataset, make_score, stats, COLUMNS

def provenance(v):return previous.PLAN if v=='Coord' else PLAN

def transforms(e,s,v,design=None):
    from decoder_spec import PLAN, file
    if design is not None:
        PLAN, file=design.PLAN, design.file
    model_plan=provenance(v) if design is None else PLAN
    d=width(e,v)
    model=Codec(d,d) if v=='Coord' else Decoder(d)
    params=load_model(file(e,s,v,'Codec'),model_plan)
    read=Readout(d)
    p=load_model(file(e,s,v,'Readout'),PLAN)
    with np.load(file(e,s,v,'Norm').with_suffix('.npz')) as f:
        assert f['protocol']==digest(model_plan)
        center,scale=j.asarray(f['center']),j.asarray(f['scale'])
    def encode(c):return (model.apply(params,c,method=model.posterior)[0]-center)/scale
    def decode(z):return read.apply(p,z,method=read.decode)
    def action(z,q):
        return jax.vmap(lambda obs:read.apply(p,z,j.broadcast_to(obs,(*z.shape[:-1],len(obs))),method=read.action),out_axes=-2)(q)
    return encode,decode,action

def run_probe(e,s,design=None):
    from decoder_spec import E, CASES, file, guard, PLAN
    if design is not None:
        E, CASES, file, guard, PLAN=design.E, design.NEW, design.file, design.guard, design.PLAN
    guard()
    assert jax.default_backend()=='gpu' and len(jax.devices())==1
    data=dataset(e,s)
    for v in CASES:
        enc,decode,act=transforms(e,s,v,design)
        for h in HEADS:
            m=name(e,v,h)
            score=make_score(width(e,v),h)
            for sid,sp in enumerate(SPLITS):
                guard()
                dest=raw(E,s,m,sp)
                if dest.exists():continue
                with np.load(modeldir(E,s)/(TASK[e]+sp+'.npz')) as f:
                    assert f['protocol']==digest(PLAN)
                    q,ref,world=f['query'],f['truth'],f['world']
                c=data[sp,SOURCES[0]][1]['context']
                true_z=enc(j.asarray(c))
                fields=dict(reconstructed=np.asarray(decode(true_z)),query=q,teacher=ref,
                            true_action=np.asarray(act(true_z,q)))
                for si,src in enumerate(SOURCES):
                    tag=src+'_'
                    x,info=data[sp,src]
                    fields.update({tag+k:a for k,a in info.items()})
                    np.testing.assert_array_equal(world,info['worlds'])
                    np.testing.assert_array_equal(c,info['context'])
                    ix=info['index']
                    n=len(ix)
                    for step in (1500,2000):
                        model=load_model(file(e,s,v,h,step),provenance(v) if design is None else PLAN)
                        for phase in ((0,1,2) if step==2000 else (1,)):
                            length=np.pad(info['lengths'][:,phase].astype('i'),(0,31 if n else 32))
                            draws=[]; action=[]
                            for i in range(0,max(1,n),32):
                                z=score(model,x[i:i+32],length[i:i+32],key(ES+sid,i+si*5000))
                                draws.append(np.asarray(decode(z)))
                                action.append(np.asarray(act(z[:,0],q)))
                            samples=np.concatenate(draws)[:n]
                            pred=np.concatenate(action)[:n]
                            if phase==0:np.testing.assert_array_equal(samples[:,0],samples[:,1])
                            action_mae=np.abs(pred-ref[ix,None]).mean((1,2,3))
                            values=np.c_[stats(e,samples,c[ix]),action_mae]
                            assert np.isfinite(values).all()
                            if phase==1:fields[tag+f'step{step}']=values
                            if step==2000:
                                fields[tag+f'stats{phase}']=values
                                fields[tag+f'draws{phase}']=samples
                                if phase==1:fields[tag+'actions']=pred
                write(dest,task=e,method=m,seed=s,split=sp,eval_seed=ES,protocol=digest(PLAN),
                      columns=np.array(COLUMNS+['action_mae']),**fields)
                note('saved',dest.name)
if __name__=='__main__':run_probe(int(sys.argv[2]),int(sys.argv[1])%100)
