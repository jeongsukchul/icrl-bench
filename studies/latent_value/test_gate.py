"""Exercise verified completion and corrupt input paths entirely in a temporary directory."""
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json,unittest,numpy as np
import dispatch as queue

class GateTests(unittest.TestCase):
    def test_complete_and_bad_budget(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pre=root/'synthesis'; gate=root/'gate.json'
            (pre/'reports').mkdir(parents=True)
            (pre/'ready.json').write_text(json.dumps(dict(E04=dict(verified=18,target=18,completed='test'))))
            (pre/'reports/E04.md').write_text('**Verification complete test**')
            (pre/'state.json').write_text(json.dumps(dict(student_files=list(range(12)),rules=dict(E04='Supported',E04_next='next'))))
            text='a,b,split,k,seeds,R_mean,C_mean,V_mean\n'
            for sp in ['ID','OOD']:
                text+=f'student_goal.sample8,student_raw.sample8,{sp},20,42/43/44,20,0,0\n'
                for seed,tag in queue.JOBS:
                    d=root/'out'/f'student_{tag}_{seed}'
                    d.mkdir(parents=True,exist_ok=True)
                    np.savez(d/(sp+'.npz'),reward=np.full((1,256,20),float(tag=='goal')),cost=np.zeros((1,256,20)),
                             budgets=np.ones(256),names=['sample8'],seeds=[0],layouts=[1],eval_seed=2026121801,K=20,H=75)
            (pre/'contrasts.csv').write_text(text)
            with patch.multiple(queue,PRE=pre,GATE=gate,I=root,ROOT=root),patch.object(queue,'review',return_value='test'):
                queue.check_gate()
                self.assertEqual(queue.read(gate)['verdict'],'Supported')
                with np.load(d/'OOD.npz') as z: invalid=dict(z)
                invalid['budgets'][0]=2.
                np.savez(d/'OOD.npz',**invalid)
                with self.assertRaises(AssertionError):queue.check_gate()
