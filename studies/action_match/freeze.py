from settings import *
from pathlib import Path
validate_replay()
files = [PLAN,HERE/'settings.py',HERE/'drive.py',HERE/'matching.py',HERE/'manifest.py',
         HERE/'device.sh',HERE/'env.sh',ROOT/'checks/worlds.json',ROOT/'checks/goal_overlap.json',
         REPO/'studies/latent_value/handoff.py', INTER/'estimator/rollout.py',
         INTER/'estimator/code/src/icrl_bench/context/estimators/native_direct_z.py',
         INTER/'estimator/code/src/icrl_bench/context/native_latent_teacher.py']
dest=ROOT/'checks/inputs.json'
assert not any((ROOT/'raw').glob('*.npz'))
store(dest,{str(p.relative_to(REPO)):sha(p) for p in files})
integrity()
