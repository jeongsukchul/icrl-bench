"""Summary of registered length and budget contrasts from verified reports only."""
from datetime import datetime
from zoneinfo import ZoneInfo
import time
from length_spec import ROOT, DESIGN, SEEDS, SPLITS, methods, fits, raw, modeldir, out, DIST, ARMS, LAST, LENS, json


def render():
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M KST')
    ready = json.loads((ROOT/'ready.json').read_text())
    lines = ['# HiddenRoute verification length and two control experiments', '',
             f'As of {stamp}. Training 42·43·44, same tasks per split, history kept across episodes. Budget 0 is restored every episode. Alchemy has no cost or budget.',
             'Each cell is cumulative Return / mean Cost / episode violation rate. Scores are shown only after Verification complete.',
             '[Registration](../../../research/protocols/20261221_length.md) · [Original comparison](E165-172.md) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)',
             'In W&B, filter by config.experiment_id, select eval or diagnostic for job_type and group by config.method. Plot cumulative_return, mean_cost, cumulative_violation against episode for ID and OOD respectively.',
             '', '|Experiment|Evaluation seed|Tasks per split|K × H|Training complete|Evaluation files|Verdict|', '|---'*7+'|']
    body = []
    for i, (task, es, n, k, h, *_) in DESIGN.items():
        eid = f'E{i}'
        complete = eid in ready
        models = [modeldir(i,s)/(m+'.json') for m in fits(i) for s in SEEDS]
        files = [raw(i,s,m,sp) for m in methods(i) for s in SEEDS for sp in SPLITS]
        def count(paths):
            return f'{sum(p.is_file() for p in paths)}/{len(paths)}' if paths else 'reused'
        title = f'[{eid}](reports/{eid}.md)' if complete else eid
        result = json.loads((out(i)/'check.json').read_text())['verdict'] if complete else 'aggregating'
        horizon = '1·5·10·25·50·75' if i==173 else str(h)
        lines.append(f'|{title} {task}|{es}|{n}|{k} × {horizon}|{count(models)}|{count(files)}|{result}|')
        if not complete:
            continue
        body += ['',f'## {title} · {task}', '',
                 f'[All episodes](reports/{eid}/episodes.md) · [Per seed](reports/{eid}/seeds.md) · [Training amount](reports/{eid}/training.md)', '']
        cells = {}
        for line in (ROOT/f'reports/{eid}.md').read_text().splitlines():
            if not line.startswith(('|ID|','|OOD|')):
                continue
            sp, name, r, c, v, *_ = line.strip('|').split('|')
            if name in methods(i):
                cells[sp,name] = f"{float(r):.2f} / {c} / " + ('—' if v=='—' else f'{float(v):.2f}%')
        assert len(cells)==len(methods(i))*2
        if i==173:
            body += ['The hypothesis is held during the episode. Step redraws at every command and Last scores only the last command. Confirmed information is kept. Absolute scores are not combined with the original rollouts.',
                     '[Same 75-command budget](reports/E173/commands.md) · [Post-hoc analysis of first discovery and later loss](reports/E173/discovery.md)', '']
            for sp in SPLITS:
                body += [f'### {sp}', '', '|Method|'+'|'.join(f'L={l}' for l in sorted(LENS))+'|', '|---'*7+'|']
                for name in (*ARMS,*LAST):
                    body.append('|'+name+'|'+'|'.join(cells[sp,f'L{l:02d}'+name] for l in sorted(LENS))+'|')
                body.append('')
        else:
            if i==174:
                body += ['OOD was adjusted post hoc to an overall episode violation rate of 15%. On ID, WritePoint and the three distributions did not reach the target, so raw scores are shown. [Active-episode risk](reports/E174/frontier.md)', '']
            else:
                body += ['Memory is the existing model, and Low and High are models retrained with the same number of labels. Replay reuses the collection history of ASTEROIDHigh. Visit distribution and interaction cost differ.', '']
            body += ['|Method|ID|OOD|','|---|---|---|']
            for name in methods(i):
                body.append(f'|{name}|'+ '|'.join(cells[sp,name] for sp in SPLITS)+'|')
    target=ROOT/'E173-176.md'
    tmp=target.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines+body)+'\n')
    tmp.replace(target)
    return all(f'E{i}' in ready for i in DESIGN)


if __name__=='__main__':
    for _ in range(720):
        if render() or (ROOT/'STOP').exists():
            break
        time.sleep(45)
