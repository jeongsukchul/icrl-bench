import json,sys,time
from count_spec import ID,SEEDS,modeldir,digest,PLAN,out
from shape_publish import package
from e40_stream import main

def generate(s):
    assert s in SEEDS and ID==159
    d=modeldir(ID,s)
    for i in range(1600):
        if (d/'FitEvidence.json').exists():break
        time.sleep(1)
    log=json.loads((d/'FitEvidence.json').read_text())
    assert log['protocol']==digest(PLAN) and log['sha']==digest(d/'FitEvidence.msgpack')
    assert len(log['rows'])==40
    meta,rows=package('E159','DarkPoint AllMax N','TrainPrior','FitEvidence',s,log['rows'],
                      environment='DarkPoint',protocol_sha=digest(PLAN),batch_size=1024)
    meta['config'].update(comparison_suite='AllMaxBudget-E159',comparison_variable='proposal_count',training_budget='4000 updates',updates=4000)
    meta['job_type']='train'
    meta['tags']+=['DarkPoint','all-max','budget-sweep']
    (out(ID)/f'fit{s}.json').write_text(json.dumps((meta,rows)))
    yield meta,rows

if __name__=='__main__':main(lambda:generate(int(sys.argv[1])))
