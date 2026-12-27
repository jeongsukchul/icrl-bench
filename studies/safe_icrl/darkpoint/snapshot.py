"""Freeze a small review packet. No credentials, models or episode trajectories."""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

from evidence import HERE, PROJECT, REPORT, ROOT, require, sha
from catalog import all_runs, PROJECT_URL


def index():
    track=ROOT.parent
    pages=[]
    for pattern in ('*/*.md','*/reports/*.md','reports/*/*.md'):
        for page in track.glob(pattern):
            if page.stem in ('findings','finding','report','results','summary','interpretation','audit',
                             'first','e01','fm_results','dark_results','nav_results','ppo_results','overview'):
                pages.append(page)
    groups={}
    for page in sorted(set(pages)):
        rel=page.relative_to(track)
        name='/'.join(rel.parts[:-1]) if rel.parts[0]=='reports' else rel.parts[0]
        groups.setdefault(name,[]).append(f'[{page.stem}](../runs/track_a_1215/{rel})')
    text=['# track_a_1215 result index','',
          'These are the report locations in the local research repository. Being in the index does not by itself mean raw-data verification or support for a hypothesis. '
          'E01–E08 reconstructed from raw data are in the [integrated judgment](SYNTHESIS.md), and the scope checked against past results is in the [mechanisms document](MECHANISMS.md).',
          '', '|Experiment bundle|Open|','|---|---|']
    for key,links in sorted(groups.items()):
        text.append(f"|{key}|"+' · '.join(links)+'|')
    (PROJECT/'research/EVIDENCE_INDEX.md').write_text('\n'.join(text)+'\n')


def freeze(tag):
    require(re.fullmatch(r'\d{4}-\d{2}-\d{2}(-[a-z0-9]+)?', tag),'date or date-suffix')
    require(not (REPORT/'error.txt').exists(), 'resolve verification errors first')
    dst=PROJECT/'research/evidence'/tag
    dst.mkdir(exist_ok=True,parents=True)
    require(not list(dst.iterdir()),'use a fresh evidence directory')
    files=['inputs.csv','episodes.csv','contrasts.csv','e05_curve.csv','e05_by_seed.csv',
           'learning.csv','cross_paired.csv','decomposition.csv','routing.csv','replay_checks.csv',
           'state.json','ready.json','adaptation.png','matrix.png']
    for name in files:
        shutil.copy2(REPORT/name,dst/name)
    with (dst/'runs.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['experiment','method','seed','job','suite','data_sha256','url'])
        for meta,rows in all_runs():
            cfg=meta['config']
            w.writerow([cfg[x] for x in ('experiment_id','method','seed','job','comparison_suite','data_sha256')]+
                       [PROJECT_URL+'/runs/'+meta['id']])
    with (dst/'models.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['path','sha256'])
        for pattern in ('out/inference_*/*/models/*/model.msgpack','out/inference_*/trained.json',
                        'out/adapt_*/trained.json','bw/training/*/config.json','bw/training/*/complete.json',
                        'inputs/*/complete.json','out/inference_*/*/models/*/metrics.jsonl'):
            for p in sorted(ROOT.glob(pattern)):
                w.writerow([p.relative_to(ROOT),sha(p)])
    source=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
            p.suffix in ('.py','.yaml','.json','.sh','.xml','.txt')]
    source+=list((PROJECT/'research/protocols').glob('*.md'))
    with (dst/'SHA256SUMS').open('w') as f:
        for p in sorted(source+[x for x in dst.iterdir() if x.name!='SHA256SUMS']):
            f.write(f'{sha(p)}  {p.relative_to(PROJECT)}\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze')
    parser.add_argument('--index',action='store_true')
    args=parser.parse_args()
    if args.index:index()
    if args.freeze:freeze(args.freeze)
