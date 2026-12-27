"""Use the installed W&B SDK metrics stream without uploading machine files."""
import time
import json
import fcntl
from e40_report import jobs40, ROOT, LINK, write
import publish
from wandb.sdk.internal.internal_api import Api
from wandb.sdk.internal.file_stream import FileStreamApi, JsonlFilePolicy, SummaryFilePolicy


def main(jobs=jobs40):
    client = publish.connect()
    _,entity,project,_,query = client
    api = Api()
    base = 'http://127.0.0.1:8080'
    assert api.settings()['base_url'].rstrip('/')==base
    settings = dict(entity=entity,project=project,base_url=base)
    for meta,rows in jobs():
        name=meta['id']
        receipt=ROOT/f'reports/wandb/{name}.json'
        with receipt.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=publish.readback(client,meta)
            if not state:
                api.upsert_run(name=name,project=project,entity=entity,display_name=meta['name'],
                               tags=meta['tags'],group=meta['group'],job_type=meta['job_type'],
                               config={k:{'value':v} for k,v in meta['config'].items()},state='running')
            start=state['historyLineCount'] if state else 0
            if not state or state['state']!='finished' or start<len(rows):
                fs=FileStreamApi(api,name,time.time(),timeout=15,settings=settings)
                fs.set_file_policy('wandb-history.jsonl',JsonlFilePolicy(start))
                fs.set_file_policy('wandb-summary.json',SummaryFilePolicy())
                fs.start()
                for i,row in enumerate(rows[start:],start):
                    fs.push('wandb-history.jsonl',json.dumps(dict(row,_step=i,_timestamp=time.time())))
                summary={k:v for row in rows for k,v in row.items()}
                fs.push('wandb-summary.json',json.dumps(summary))
                fs.finish(0)
            for _ in range(20):
                state=publish.readback(client,meta)
                if state and state['state']=='finished' and state['historyLineCount']==len(rows):
                    break
                time.sleep(.5)
            else:
                raise ValueError(name)
            q='query($e:String!,$p:String!,$n:String!){project(entityName:$e,name:$p){run(name:$n){history(samples:100)}}}'
            if len(rows)>100:
                q=q.replace('samples:100',f'samples:{len(rows)}')
            actual=query(q,e=entity,p=project,n=name)['project']['run']['history']
            assert len(actual)==len(rows)
            for raw,row in zip(actual,rows):
                obj=json.loads(raw)
                assert all(abs(obj[k]-v)<1e-6 for k,v in row.items())
            write(receipt,id=name,length=len(rows),sha=meta['config']['data_sha256'],url=LINK+'/runs/'+name)
            print('verified',name,len(rows),flush=True)


if __name__=='__main__':
    main()
