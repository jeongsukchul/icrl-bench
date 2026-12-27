"""Common local W&B metadata for the two complementary offline checks."""
import hashlib
import json
from results import ROOT, LINK, rid, outdir, write


def package(e,title,baseline,method,seed,rows,**config):
    cfg = dict(experiment_id=e,comparison_suite='family-1219-'+e,comparison_variable='method',
               method=method,baseline=baseline,seed=seed,attempt=1,updates=0,training_budget='offline diagnostic',
               data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,allow_nan=False).encode()).hexdigest(),**config)
    return dict(id=rid(e,method,seed),name=f'{e} · {method} · s{seed:02d}',group=e+' · '+title,
                job_type='diagnostic',config=cfg,
                tags=['icrl-comparison',e,title.lower().replace(' ','-'),method]),rows


def draft_text(e, lines, verdict):
    """Keep the checked verdict visible even if the caller only supplied tables."""
    if not isinstance(verdict,str) or not verdict.strip():
        raise ValueError(f'{e} verdict text missing')
    body='\n'.join(lines)+'\n'
    if not body.startswith('# '):
        body=f'# {e}\n\n'+body
    if verdict not in body:
        title,_,rest=body.partition('\n')
        body=title+'\n\n**'+verdict+'**\n\n'+rest
    return body


def report(e,lines,verdict,paths,jobs):
    d=outdir(e)
    records=list(jobs())
    assert len(set(m['id'] for m,_ in records))==len(records)
    job_type=records[0][0]["job_type"]
    lines += ['',f'[Local W&B]({LINK}): select config.experiment_id={e}, {job_type}, then group by config.method. [Pre-registration]({e}/registered.md)','']
    for m,_ in records:
        lines.append(f"- [{m['name']}]({LINK}/runs/{m['id']})")
    (d/'draft.md').write_text(draft_text(e,lines,verdict))
    write(d/'check.json',verdict=verdict,runs=len(records),
          sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    print('\n'.join(lines[:13]))
