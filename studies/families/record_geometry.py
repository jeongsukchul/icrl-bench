"""Record a verified decision without changing completion state for other IDs."""
from pathlib import Path
def record(e,title,body,extra):
    root=Path(__file__).resolve().parents[2]/'research'
    link=f'[{e}](../runs/track_a_1215/families_1218/reports/{e}.md)'
    assert (root/link.split('(')[1][:-1]).is_file()
    old=f'E{int(e[1:])-1}'
    for name in ('SYNTHESIS','RESEARCH_TREE'):
        file=root/(name+'.md')
        value=file.read_text()
        if link in value:continue
        ix=value.index('['+old+'](')
        value=value[:ix]+link+' · '+body+'\n\n'+value[ix:]
        file.write_text(value.replace('E30–'+old+'\n','E30–'+e+'\n',1))
    for name,content in dict(DECISION_LOG=body,**extra).items():
        file=root/(name+'.md')
        entry='\n## 2026-12-19 · '+link+' '+title+'\n\n'+content+'\n'
        if entry not in file.read_text():
            with file.open('a') as f:f.write(entry)
if __name__=='__main__':
    record('E45','Action distance','For the controlled DarkPoint FM, the far-side−near-side action error is ID +0.00247, OOD +0.00282. On ID 3/3 passed the pre-registered criterion. The sample-bias point raised by Fable was verified with a ground-truth binomial redraw and a per-map bootstrap. Controlling for goal distance and several directions, the OOD partial correlation is 0.048, so the causal evidence for single-action compression is weak. Only a small-scale offline alignment is compared on the existing frozen data. Stopping SCARED and prioritizing a separate distillation are maintained.',dict(
    EXPERIMENT_REGISTRY='3 frozen diagnostic seeds and 6 W&B runs verified. No failures. 0 environment transitions.',
    HYPOTHESES='For two hypotheses that are far apart in representation, the reconstruction error can grow even if the actual first actions are similar. The difficulty of the data and the goal spacing are considered separately.',
    MECHANISMS='With 16 shared directions, the rank correlation with latent distance rose on ID from 0.412 with a single first observation to 0.676. This is distinguished from responses that pass through several states during a rollout.',
    OPEN_ANOMALIES='The 25 Alchemy pairs with the same first action diverge on 3 axes. FM estimation error and error of the policy itself need to be told apart.',
    WANDB='6 E45 diagnostic runs; group by config.method and check ID/delta, OOD/delta, OOD/partial.'))
