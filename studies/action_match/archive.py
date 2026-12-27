"""Record the final E22 receipts and small aggregate tables with the research notes."""
import shutil
from settings import *
from publish_results import jobs

def archive():
    integrity()
    dest=REPO/'research/evidence/2026-12-18/action_match'
    dest.mkdir(exist_ok=True,parents=True)
    record=read(REPORT/'verified.json')
    assert read(REPORT/'independent.json')['checked'] and len(record['files'])==20
    assert read(ROOT/'status.json')['done']==20
    receipts={}
    for meta,rows in jobs():
        p=ROOT/'reports/wandb'/(meta['id']+'.json')
        receipt=read(p)
        assert receipt['sha']==meta['config']['data_sha256'] and receipt['length']==len(rows)==20
        receipts[meta['id']]=receipt
    assert len(receipts)==20
    store(dest/'wandb.json',receipts)
    for name,h in {**record['tables'],**read(REPORT/'supplement.json')}.items():
        assert sha(REPORT/name)==h
    artifacts=[REPORT/f for f in ('curves.csv','checks.csv','contrasts.csv','discovery.csv','k6.csv',
                       'independent.json','verified.json','supplement.json','summary.png')]
    artifacts += [ROOT/'checks'/name for name in ('E22-review.md','design.md','dev-review.md',
                  'weights.json','goal_overlap.json','worlds.json','inputs.json','replay.json','analysis.sha256','dev1/comparison.json')]
    for p in artifacts:
        if p.exists():
            shutil.copyfile(p,dest/p.name)
            assert sha(p)==sha(dest/p.name)
    stamp=read(ROOT/'ready.json')['E22']
    assert stamp['verified']==stamp['target']==20
    data=dict(experiment='E22',runs=len(receipts),report=sha(ROOT/stamp['file']),registered=stamp,
              review=(dest/'E22-review.md').exists())
    store(dest/'receipt.json',data)
    store(ROOT/'checks/E22-published.json',data)
    print(data)
if __name__=='__main__': archive()
