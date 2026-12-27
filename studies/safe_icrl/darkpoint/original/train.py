"""History + frozen Gaussian z Student (general 3D recipe); only the Teacher that labelled z changes."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,yaml,jax
from run_paired_darkpoint import run_student
assert len(jax.devices())==1 and 'Blackwell' in jax.devices()[0].device_kind
target,seed=sys.argv[1],int(sys.argv[2])
cfg=yaml.safe_load((Path(os.environ['GENERAL'])/'study.yaml').read_text())
cfg.pop('seeds');arm=cfg.pop('arms')['gaussian']
name=f'{target}_s{seed}'
folder=Path('training')/name
folder.parent.mkdir(exist_ok=True)
cfg.update(seed=seed,latent_input=f'gaussian_{target}',output=folder.resolve(),source=Path('prep')/name)
print('Training',name,arm,folder,flush=True)
run_student(SimpleNamespace(**cfg),arm=arm,models=Path('models')/name)
