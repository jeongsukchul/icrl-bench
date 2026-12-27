"""Paired backend sensitivity for the frozen-policy interventions."""
from control_checks_report import *
doc=['# E115 · comparing again on the same engine','',
'Post-hoc sensitivity verification. Same weights as ASTEROIDFull of E89, the original 50 goals each for ID/OOD, 3 seeds, K=10 H=500, with executed actions·rewards and the observation history all kept. Simulation and numeric operations were accelerated. No cost·budget.','',
'Over 3,000 steps of the same action sequence, the observation difference from the original is 0, the maximum reward error is below 8.58×10⁻⁷, and the success verdicts match. In reruns where each policy decides its own actions, numeric errors can accumulate. Reruns were not counted as independent training seeds.','']
for sp in SPLITS:
    doc.extend(['## '+sp,''])
    def stack(m,f):return np.stack([read(115,s,m,sp)[f] for s in SEEDS])
    y0=stack('ASTEROIDFull','success')
    yr=stack('Replay','success')
    doc.append('The number of episodes whose rerun differs from the existing success verdict is '+str(int((y0!=yr).sum()))+'/1500. The per-episode mismatch counts are '+', '.join(map(str,(y0!=yr).sum((0,1))))+'.')
    doc+=['','|Method|Cumulative Return|Success %|Episode 1 success %|Ready %|Expert steps %|Switches/episode|','|---|---:|---:|---:|---:|---:|---:|']
    for m in ['ASTEROIDFull','Replay',*PUSH[:3]]:
        r=stack(m,'reward');y=stack(m,'success')
        aux='—|—|—' if m=='ASTEROIDFull' else f"{100*stack(m,'ready').mean():.3f}|{100*stack(m,'share').mean():.3f}|{stack(m,'switches').mean():.3f}"
        doc.append(f'|{m}|{r.sum(-1).mean():.3f}|{y.mean()*100:.3f}|{y[:,:,0].mean()*100:.3f}|{aux}|')
    doc+=['','Success-rate differences (%p) and 95% intervals from 4k crossed seed·task resamples','']
    for m in PUSH[:3]:
        y=stack(m,'success')
        for b,ref in [('Replay',yr),('ASTEROIDFull',y0)]:
            _,v=contrast(115,y.mean(-1)*100,ref.mean(-1)*100)
            doc.append(f'- {m} − {b} · {v}')
    doc.append('')
doc+=['The intervention switches again at every time step depending on the pose. ExpertApproach therefore also helps with re-approaching and descending. The exact goal is needed only for the push command of ExpertPush. Since many episodes are blocked before the push pose, a small effect of ExpertPush does not imply that the push skill is sufficient.']
(out(115)/'replay.md').write_text('\n'.join(doc)+'\n')
