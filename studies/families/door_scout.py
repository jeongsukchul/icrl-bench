"""E262. Matched SCOUT reference on E260 worlds. One process per locked V100."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

P = Path(__file__).resolve().parent
REPO = P.parents[1]
ROOT = REPO / 'runs/track_a_1215/families_1218'
DR = ROOT / 'door'
D = ROOT / 'reports/E262'
OLD = ROOT / 'reports/E260'
SOURCE = ROOT / 'raw/E260-trials.json'
RAW = ROOT / 'raw/E262'
ES, BS = 2026135258, 2026135262
STEPS = {'SCOUT5One': 5, 'SCOUT5': 5, 'SCOUT1': 1, 'SCOUT0': 0, 'SCOUT5Joint': 5}
PRIOR = json.loads((OLD/'manifest.json').read_text())
CASES = PRIOR['cases']
TOTAL = len(CASES) * len(STEPS)
SEEDS = PRIOR['seeds']
NAMES = PRIOR['methods'] + list(STEPS)


def log(msg):
    line = time.strftime('%F %T KST') + ' | E262 ' + msg
    with (ROOT.parent/'RESEARCH.log').open('a') as out:
        print(line, file=out)
    print(line, flush=True)


def guard():
    if (REPO/'research/PAUSE_AUTONOMY').exists() or any(
            (d/t).exists() for d in (REPO, ROOT.parent, ROOT, ROOT/'chat', D, ROOT.parent/'transfer_interventions_1217')
            for t in ('STOP', 'PAUSE')):
        raise SystemExit(8)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def meta():
    assert SEEDS == [42, 43, 44] and ES == PRIOR['eval_seed'] and len(CASES) == 230
    assert digest(SOURCE) == json.loads((OLD/'check.json').read_text())['sha256'][SOURCE.name]
    for name, sha in PRIOR['sha256'].items():
        assert digest(REPO/name) == sha, name
    paths = [SOURCE, OLD/'manifest.json', OLD/'check.json', D/'registered.md',
             P/'door_scout.py', P/'door_scout_finish.py', P/'door235.py', P/'device.sh',
             DR/'door.pt', DR/'door_physics235.py', DR/'SCOUT/metadata/multimodal_door.json']
    paths += sorted((DR/'SCOUT/scout').rglob('*.py'))
    return dict(experiment_id='E262', comparison_suite='door262', comparison_variable='policy_feedback_contact',
                baseline='ASTEROID', methods=NAMES, seeds=SEEDS, external_checkpoint_id=0,
                attempt=1, eval_seed=ES, bootstrap_seed=BS, cases=CASES, steps=STEPS,
                primary='OOD SCOUT5One - FMVerify at 20 attempts', tags=['E262','icrl-comparison','scout','door'],
                training_budget='frozen E235 and external door.pt, zero updates to weights',
                evaluation_protocol=PRIOR['evaluation_protocol'], new_trials=TOTAL, expected=9660+TOTAL,
                template='paired contrasts, contacts, original objects, curves and local W&B',
                trigger='all 1150 external and 9660 E260 trials validated',
                sha256={str(p.relative_to(REPO)):digest(p) for p in paths})


def trial(model, name, i):
    from door235 import R, run, np
    from scipy.spatial import cKDTree
    adapt, make = R.adapt_from_history, R._make_env
    deltas, trace = [], []

    def history(net, points, pcs, actions, flows, **kw):
        assert len(pcs) == len(actions) == len(flows)
        assert points.shape == (1200, 3) and kw['n_steps'] == STEPS[name]
        if name == 'SCOUT5Joint':
            feedback = flows
        else:
            if len(pcs) > len(deltas):
                before = pcs[-1]
                _, idx = cKDTree(points).query(before, workers=1)
                deltas.append(points[idx] - before)
            assert len(deltas) == len(pcs)
            feedback = deltas
        trace.append(dict(n=len(pcs), cloud=hashlib.sha256(points.tobytes()).hexdigest()))
        return adapt(net, points, pcs, actions, feedback, **kw)

    def env(*args, **kw):
        instance = make(*args, **kw)
        teleport = instance.teleport

        def contact(points, vectors, **opts):
            assert len(points) == len(vectors) == 4800
            proposal = np.r_[points[0], vectors[0]]
            assert np.isfinite(proposal).all()
            if name == 'SCOUT5One':
                points, vectors = points[:1], vectors[:1]
            index, hit = teleport(points, vectors, **opts)
            trace[-1].update(top=proposal.tolist(), hit=bool(hit),
                             tested=int(index+1 if hit else len(points)))
            return index, hit

        instance.teleport = contact
        return instance

    sp, obj, rep = CASES[i]
    with patch.object(R,'adapt_from_history',history), patch.object(R,'_make_env',env):
        y = run(model, obj, ES+i, STEPS[name])
    assert len(trace) == y['attempts'] and sum(t['hit'] for t in trace) == y['contacts']
    return dict(method=name, seed=0, split=sp, obj=obj, trial=rep, eval_seed=ES+i, trace=trace, **y)


def worker():
    from door235 import R, torch, get_task_config, write, CASES as actual
    assert [list(c) for c in actual] == CASES
    assert torch.cuda.device_count() == 1 and 'V100' in torch.cuda.get_device_name(0)
    model = R.SCOUT(get_task_config('door').model)
    model.load_checkpoint_dict(torch.load(DR/'door.pt', map_location='cpu', weights_only=True))
    model.to('cuda').eval()
    # Interleave train/test assets, without changing any world's seed.
    order = sorted(range(230), key=lambda i: (i % 5, i % 60, i))
    for i in order:
        guard()
        with (D/f'case-{i}.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            first = None
            for name in STEPS:
                guard()
                dest = RAW/f'{name}-{i:03d}.json'
                if dest.exists():
                    x = json.loads(dest.read_text())
                else:
                    x = trial(model, name, i)
                    write(dest, x)
                    print(time.strftime('%T'), name, i, x['success'], x['attempts'], flush=True)
                assert (x['method'],x['eval_seed']) == (name,ES+i)
                first = first or x['trace'][0]
                check_first(first, x['trace'][0])


def check_first(base, step):
    import numpy as np
    assert base['cloud'] == step['cloud'] and step['n'] == 0
    np.testing.assert_allclose(step['top'], base['top'], rtol=0, atol=1e-6)


def idle(gpu):
    prefix = ['nvidia-smi','-i',str(gpu),'--format=csv,noheader,nounits']
    def query(key):
        return subprocess.check_output(prefix+[key], text=True, timeout=10).strip()
    name, used = query('--query-gpu=name,memory.used').split(',')
    return 'V100' in name and int(used)<128 and not query('--query-compute-apps=pid')


def pipeline():
    guard()
    assert json.loads((D/'manifest.json').read_text()) == meta()
    with (D/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        if (D/'check.json').exists() and not D.with_suffix('.md').exists():
            from finalize import finalize
            finalize('E262','E262')
            return
        children = {}
        while True:
            guard()
            for gpu, proc in list(children.items()):
                rc = proc.poll()
                if rc is not None:
                    del children[gpu]
                    if rc not in (0, 8):
                        raise RuntimeError(f'V100 {gpu} failed {rc}, see E262-{gpu}.log')
            count = len(list(RAW.glob('*.json')))
            if count == TOTAL and not children:
                break
            if count < TOTAL and not children:
                for gpu in (2, 4, 7, 0, 1, 5, 6):
                    if len(children) == 4:
                        break
                    if not idle(gpu):
                        continue
                    with (ROOT/'logs'/f'E262-{gpu}.log').open('a') as out:
                        children[gpu] = subprocess.Popen(
                            ['bash', str(P/'device.sh'), str(gpu), f'E262-{gpu}', 'door_scout.py'],
                            stdout=out, stderr=subprocess.STDOUT)
            status = f'{count}/{TOTAL} saved, V100 {list(children)}, contrast of per-attempt contact limit and observation history'
            log(status)
            (D/'status.md').write_text('# E262 SCOUT\n\n'+time.strftime('%F %T KST')+' · '+status+'\n\n[Design](registered.md)\n')
            time.sleep(30)
        subprocess.run([sys.executable, '-Bu', str(P/'door_scout_finish.py')], check=True)


if __name__ == '__main__':
    guard()
    mode = sys.argv[1]
    if mode == 'register':
        assert (D/'registered.md').read_bytes() == (REPO/'research/protocols/20261222_scout_observed.md').read_bytes()
        with (D/'manifest.json').open('x') as file:
            json.dump(meta(), file, ensure_ascii=False)
    elif mode == 'pipeline':
        pipeline()
    elif mode.isdigit():
        py = Path.home()/'miniconda3/envs/fasttd3/bin/python'
        if 'fasttd3' not in sys.executable:
            os.execv(str(py), [str(py), '-Bu', __file__, mode])
        worker()
    else:
        raise ValueError(mode)
