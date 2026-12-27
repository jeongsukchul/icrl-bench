"""Keep the small verification receipts and tables in research alongside the run-local originals."""
import sys, shutil
from config_next import *
from local_runs import jobs
from tables import read_rows

def archive(exp):
    summary=ROOT/'reports'/exp
    record=read(summary/'verified.json')
    dest=REPO/'research/evidence/2026-12-18/latent_next'/exp
    dest.mkdir(parents=True,exist_ok=True)
    receipt={}
    for meta,rows in jobs(exp):
        p=ROOT/'reports/wandb'/(meta['id']+'.json')
        d=read(p)
        assert d['length']==len(rows) and d['sha']==meta['config']['data_sha256']
        assert d['id'] not in receipt
        receipt[d['id']]=d
    assert len(receipt)==len(SEEDS[exp])*(12 if exp=='E19' else 6)
    store(dest/'wandb.json',receipt)
    for k,h in {**record['tables'],**record.get('exploratory',{})}.items():
        assert sha(summary/k)==h
    assert read(summary/'independent.json')['checked']
    files=[summary/'verified.json',summary/'independent.json',summary/'contrasts.csv',summary/'curves.csv',summary/'checks.csv',
           ROOT/'checks'/f'{exp}-review.md',ROOT/'checks'/'design-review.md',ROOT/'checks'/'goal_overlap.json',
           ROOT/'checks'/'launch.sha256',ROOT/'checks'/'worlds.json']
    if exp=='E19':files.extend([summary/'direct_z_readback.csv',summary/'subgroups.csv'])
    else:files.extend([summary/'discovery.csv',ROOT/'checks/E20-replay.json'])
    for p in files:
        if p.exists():
            shutil.copyfile(p,dest/p.name)
            assert sha(p)==sha(dest/p.name)
    store(dest/'receipt.json',dict(report=sha(ROOT/'reports'/f'{exp}.md'),experiment=exp,
                                  results=len(record['files']),runs=len(receipt),
                                  review=(dest/f'{exp}-review.md').is_file()))
    print(exp,len(receipt),'W&B readbacks and',len(record['files']),'source records')

if __name__=='__main__':archive(sys.argv[1])
