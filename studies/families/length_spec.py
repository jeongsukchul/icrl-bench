"""Immutable design and run inventory for the command length experiments."""
import json
from prefix_spec import ROOT,REPO,SEEDS,SPLITS,write,note,modeldir,out,digest,raw
PLAN=REPO/'research/protocols/20261221_length.md'
LENS=(1,75,5,10,25,50)
HEADS=('Point','Gaussian','GMM4','FM')
DIST=HEADS[1:]
BASE=('DPT','ASTEROID')
FITS=(*BASE,*HEADS,'Control')
ARMS=(*BASE,'DPTHold','ASTEROIDHold',*HEADS,*[h+'Step' for h in DIST],'Uniform','Oracle')
LAST=tuple(m+'Last' for m in (*BASE,*HEADS,*[h+'Step' for h in DIST]))
RISK=('DPTFull','ASTEROIDFull','DPTMemory','ASTEROIDMemory','WritePoint','PointNoise','WriteGaussian','WriteGMM4','WriteFM')
MATCH=('DPTLow','ASTEROIDLow','DPTHigh','ASTEROIDHigh','DPTReplay','DPTMemory','ASTEROIDMemory')
DESIGN={173:('RouteLength',2026123573,256,20,75,'Point','command_length'),
        174:('HiddenRoute',2026123369,256,20,75,'WritePoint','matched_risk'),
        175:('HiddenRoute',2026123575,256,20,75,'DPTMemory','label_budget'),
        176:('Alchemy',2026123576,1536,10,2,'DPTMemory','label_budget')}
def methods(i):
    if i==173:return [f'L{l:02d}{m}' for l in LENS for m in (*ARMS,*LAST)]
    return list(RISK if i==174 else MATCH)
def fits(i):
    if i==173:return [f'L{l:02d}{m}' for l in LENS for m in FITS]
    return [] if i==174 else list(MATCH[:5])
def check(i):
    for root in [REPO,ROOT,ROOT.parent,ROOT.parent/'transfer_interventions_1217']:
        if any((root/x).exists() for x in ('STOP','PAUSE')):raise SystemExit(8)
    assert digest(PLAN)==digest(out(i)/'registered.md')==json.loads((out(i)/'manifest.json').read_text())['protocol']
def register():
    for i,(task,es,n,k,h,b,var) in DESIGN.items():
        d=out(i)
        d.mkdir(exist_ok=False)
        (d/'registered.md').write_bytes(PLAN.read_bytes())
        write(d/'manifest.json',experiment_id=f'E{i}',comparison_suite=f'Length-E{i}',comparison_variable=var,baseline=b,
              task=task,eval_seed=es,trials_per_split=n,K=k,H=h,seeds=SEEDS,methods=methods(i),fits=fits(i),attempt=1,
              updates=1200 if i==173 else 0 if i==174 else 4000,batch_size=64,expected_split_files=len(methods(i))*6,
              protocol=digest(PLAN),tags=['paired-eval','memory',var],trigger='length_finish.py after validated pairs and all train histories',
              template='verdict, matched contrasts, split metrics, adaptation, seeds, review, W&B')
        for s in SEEDS:modeldir(i,s).mkdir(parents=True,exist_ok=True)
        with (REPO/'research/EXPERIMENT_REGISTRY.md').open('a') as f:
            f.write(f'\n- E{i} {task} {var} · [Design](protocols/{PLAN.name}) · [Registration](../runs/track_a_1215/families_1218/reports/E{i}/manifest.json) · {es} · 42–44\n')
if __name__=='__main__':register()
