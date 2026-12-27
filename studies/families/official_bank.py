"""Compile public observation and transition tables from the official chemistry generator."""
import sys
from pathlib import Path
import numpy as np
from common import ROOT,write
V=ROOT.parent/'dp9_1216/vendor'
sys.path[:0]=[str(V/v) for v in ('buf','external','dm_alchemy-master')]
from dm_alchemy import symbolic_alchemy as al
from dm_alchemy.types import stones_and_potions as ap

def native(level,seed):
    return al.get_symbolic_alchemy_level('alchemy/perceptual_mapping_randomized_with_'+level,
        seed=int(seed),num_trials=10,max_steps_per_trial=20,num_stones_per_trial=3,
        num_potions_per_trial=12,end_trial_action=False,observe_used=True)

def tables(env):
    env.reset()
    c=env._chemistry
    nodes=ap.possible_latent_stones()
    lut={tuple(x.latent_coords):i for i,x in enumerate(nodes)}
    means=[]
    pay=[]
    for x in nodes:
        y=ap.unalign(c.stone_map.apply_inverse(x),c.rotation)
        means.append([*y.perceived_coords,y.reward/3,0])
        pay.append(y.reward+12*(y.reward==3))
    means.append([2,2,2,2,1])
    moves=np.arange(8)[:,None].repeat(6,axis=1)
    for a,edges in c.graph.edge_list.edges.items():
        for b,(_,p) in edges.items():
            colour=c.potion_map.apply_inverse(p.latent_potion()).index()
            moves[lut[tuple(a.coords)],colour]=lut[tuple(b.coords)]
    starts=[]; colours=[]
    for k in range(10):
        stones=env.game_state.existing_stones()
        pots=env.game_state.existing_potions()
        starts.append([lut[tuple(s.latent)] for s in sorted(stones,key=lambda s:s.idx)])
        colours.append([c.potion_map.apply_inverse(p.latent_potion()).index() for p in sorted(pots,key=lambda p:p.idx)])
        if k<9:env._new_trial()
    # 9 signed axis entries, three signs, rotation and 48 conditional edge flags.
    perm=np.eye(3)[list(c.potion_map.dim_map)]*np.asarray(c.potion_map.dir_map)
    z=np.r_[perm.flatten(),c.stone_map.latent_pos_dir,c.rotation.flatten(),(moves!=np.arange(8)[:,None]).flatten()]
    return dict(world=z.astype('f'),moves=moves.astype('i'),pay=np.array(pay,'i'),
                obs=np.array(means,'f'),stones=np.array(starts,'i'),pots=np.array(colours,'i'))

def build(path,rot,seed):
    # Memoize the deterministic graph distribution only. No cache of random draws.
    orig=al.graph_distr
    constraints=al.possible_constraints()
    distribution=orig(constraints)
    al.possible_constraints=lambda:constraints
    al.graph_distr=lambda cs:distribution if cs is constraints else orig(cs)
    bank=set()
    for j,(sp,n) in enumerate([('train',256),('ID',128),('OOD',128)]):
        level=('rotation_and_' if rot else '')+('bottleneck3' if j==2 else 'random_bottleneck')
        rows=[]
        s=seed+100000*j
        while len(rows)<n:
            a=tables(native(level,s))
            a['source']=np.int64(s)
            s+=1
            tag=a['world'].tobytes()
            if tag in bank:continue
            bank.add(tag)
            rows.append(a)
        write(path/(sp+'.npz'),level=level,**{k:np.stack([row[k] for row in rows]) for k in rows[0]})
        print(sp,level,len(rows),s,flush=True)

if __name__=='__main__':
    from parity_spec import check,out
    e=int(sys.argv[1])
    check(e)
    build(out(e),e==177,2026124000+e)
