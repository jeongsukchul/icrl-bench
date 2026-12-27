"""Check goal overlap independently of the hazards, including saved Teacher training draws."""
from config_next import *

def goal(x):
    return set(x.tobytes() for x in np.asarray(x,dtype='<f4').reshape(-1,9,2)[:,0])

def main():
    held=set()
    for e,parts in STREAM.items():
        for sp,streams in parts.items():
            for st in streams:
                x=worlds(e,st)[0]
                held.update(goal(x))
    assert len(held)==1536
    files=read(ROOT/'checks/worlds.json')['inputs']
    for path in files:
        with np.load(REPO/path) as f:
            x=f[next(k for k in ('layouts','layout','world') if k in f)]
            assert not held.intersection(goal(x))
    count=0
    for tag,seeds in [('goal',range(42,47)),('raw',range(42,45))]:
        for s in seeds:
            folder=REPO/f'runs/darkpoint_order_1216/{tag}_s{s}/teacher'
            paths=list((folder/'scenarios').glob('*.json'))
            assert len(paths)==read(folder/'progress.json')['round']>0
            for f in paths:
                x=goal(read(f)['layout'])
                assert not held.intersection(x)
                count+=len(x)
    print(len(held),'new goals,',count,'teacher draws, no overlaps')
    store(ROOT/'checks/goal_overlap.json',dict(held=len(held),prior_files=len(files),teacher_draws=count,overlap=0))

if __name__=='__main__':main()
