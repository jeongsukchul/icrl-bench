"""Reproduce E173 training indices with the original private generator, without fitting."""
import torch
from length_spec import LENS, SEEDS, FITS, modeldir, out, json


def indices(seed, length, online):
    gen=torch.Generator().manual_seed(seed+7766)
    tasks, attempts, ticks=[],[],[]
    archive=[]
    for t in range(1200):
        if online:
            if t%60==0:
                archive.append(torch.randperm(1024,generator=gen)[:32])
                ids=torch.cat(archive)
            row=torch.randint(len(ids),(64,),generator=gen)
            tasks.append(ids[row])
            attempts.append(row//32)
        else:
            tasks.append(torch.randint(1024,(64,),generator=gen))
            attempts.append(torch.randint(20,(64,),generator=gen))
        ticks.append(torch.randint(length,(64,),generator=gen))
    task,attempt,tick=map(torch.cat,(tasks,attempts,ticks))
    assert len(task)==76800
    prefix=task*20+attempt
    return len(task.unique()),len(prefix.unique()),len((prefix*length+tick).unique())


def render():
    torch.set_num_threads(1)
    rows=['# E173 training amount check', '',
          'Each model was trained with 1,200 updates × 64. The task, episode and command indices were reconstructed with the training-only random generator. Unique rows are the index combinations actually used and can differ from the number of numerically distinct answers. The estimator counts tasks and episodes, and the action model counts up to the command time point.',
          '', 'The common fixed histories were generated once per length and seed as 1,024 tasks × 20 episodes × L commands. The separate Student histories run only the first j−1 episodes of 32 tasks at stage j, for a total of 6,080 × L commands. The expert answer is attached to the input of the last episode.',
          '', '**Implementation scope** · The first stage of the ASTEROID-style scheme takes an empty history and expert action labels. The first demonstration trajectory is not put into later inputs. From stage 2 the Student history is newly collected and 640 inputs are accumulated at 32 per stage. The last bundle is exposed only to the last 60 updates. The confirmed-value mask during training was not stored. Do not read this as a reproduction of the original paper.',
          '', '|Method|Seed|Updates|Seconds|Supervision target|Label uses|Unique tasks|Unique rows|Additional Student commands|','|---'*9+'|']
    for length in sorted(LENS):
        for seed in SEEDS:
            idx=[indices(seed,length,x) for x in (False,True)]
            for name in FITS:
                m=f'L{length:02d}'+name
                log=json.loads((modeldir(173,seed)/(m+'.json')).read_text())['rows'][-1]
                online=name=='ASTEROID'
                n,prefix,command=idx[online]
                action=name in ('Control','DPT','ASTEROID')
                rows.append(f"|{m}|{seed}|{log['train/updates']}|{log['train/seconds']:.1f}|{'action' if action else 'corridor and goal'}|76800|{n}|{command if action else prefix}|{6080*length if online else 0}|")
    (out(173)/'training.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':render()
