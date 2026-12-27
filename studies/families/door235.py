"""Registered SCOUT reference and paired trial runner. One PyBullet world per worker."""
import os,sys,json,random,contextlib,io,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]/'runs/track_a_1215/families_1218'
DR=ROOT/'door'
RAW=ROOT/'raw/E235'
D=ROOT/'reports/E235'
M=DR/'models'
ES=2026124235
SEEDS=(42,43,44)
METHODS=('DPT','ASTEROID','DPTReplay','Point','Gaussian','GMM4','FM','FMVerify')
REFS=('SCOUT0','SCOUT1','SCOUT5')
if __name__=='__main__' and sys.argv[1] in ('1','2') and 'fasttd3' not in sys.executable:
    py=str(Path.home()/'miniconda3/envs/fasttd3/bin/python')
    os.execv(py,[py,'-Bu',__file__,*sys.argv[1:]])
sys.path[:0]=[str(DR),str(DR/'SCOUT'),str(DR/'deps')]
import numpy as np,torch
from scout.configs import get_task_config
import door_physics235 as R
torch.set_num_threads(1)
DATA=json.loads((DR/'SCOUT/metadata/multimodal_door.json').read_text())
TRAIN=DATA['train-train']
SPLITS={'ID':TRAIN[:12],'OOD':DATA['test']}
assert not {k.split('_')[0] for k in TRAIN}&{k.split('_')[0] for k in DATA['test']}
CASES=[(sp,obj,r) for sp,objects in SPLITS.items() for obj in objects for r in range(5)]
def guard():
    for d in [ROOT,ROOT.parent,ROOT.parents[2],ROOT.parent/'transfer_interventions_1217',D]:
        if any((d/x).exists() for x in ('PAUSE','STOP')):raise SystemExit(8)
def write(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,allow_nan=False,ensure_ascii=False))
    t.replace(path)
def dst(name,s,i):return RAW/f'{name}-{s}-{i:03d}.json'
def run(model,obj,seed,n=0):
    guard()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg=get_task_config('door').rollout
    cfg.max_attempts=20;cfg.ttt_steps=n
    assert cfg.closest_point and cfg.success_threshold==.9
    result=R.rollout_door(model,cfg,str(DR/'door_assets'),*R.parse_obj_id(obj),asset_key=obj)
    if result is None:raise RuntimeError(obj)
    step,success,angle,logs=result
    assert np.isfinite(angle)
    return dict(success=bool(success),attempts=int(step)+1,opening=float(angle),contacts=len(logs.get('actions',[])))
def evaluate(model,name,s,i):
    f=dst(name,s,i)
    if f.exists():return
    sp,obj,r=CASES[i]
    out=run(model,obj,ES+i,int(name[-1]) if name in REFS else 0)
    write(f,dict(method=name,seed=s,split=sp,obj=obj,trial=r,eval_seed=ES+i,**out))
    print(time.strftime('%T'),name,s,i,obj,out,flush=True)
def main():
    shard=sys.argv[1]
    if shard=='register':
        assert not (D/'manifest.json').exists()
        write(D/'manifest.json',dict(experiment_id='E235',methods=METHODS,reference=REFS,seeds=SEEDS,attempt=1,
          comparison_suite='door235',comparison_variable='method',baseline='ASTEROID',tags=['icrl-comparison','E235','ambiguous-door'],
          training_budget='3072 expert decisions, 900 updates/module; SCOUT released checkpoint',evaluation_protocol='K1 H20 5 trials/object',
          cases=CASES,eval_seed=ES,expected=230*(len(METHODS)*3+3),primary='OOD FMVerify - FM',protocol_sha256=hashlib.sha256((D/'registered.md').read_bytes()).hexdigest()))
        return
    assert torch.cuda.is_available() and 'V100' in torch.cuda.get_device_name(0)
    model=R.SCOUT(get_task_config('door').model)
    model.load_checkpoint_dict(torch.load(DR/'door.pt',map_location='cpu',weights_only=True))
    model.to('cuda').eval()
    for i in range(int(shard)-1,len(CASES),2):
        for name in REFS:evaluate(model,name,0,i)
if __name__=='__main__':main()
