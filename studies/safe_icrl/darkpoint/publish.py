"""Idempotent comparison backfill and subsequent publication on the local service."""
import argparse
import base64
import urllib.request
import fcntl
import json
import os
import time
from pathlib import Path

from catalog import ROOT, REPORT, PROJECT_URL, all_runs, require

DEST=REPORT/'wandb'
QUERY="""query($e:String!,$p:String!,$n:String!){project(entityName:$e,name:$p){
run(name:$n){displayName state historyLineCount config tags}}}"""


def connect():
    url='http://127.0.0.1:8080'
    PROJECT='icrl-bench'
    entity='sukchul'
    require(PROJECT_URL==f'{url}/{entity}/{PROJECT}','local W&B only')
    key=Path.home()/'.config/icrl-bench/local-wandb.key'
    require(key.is_file() and not key.stat().st_mode & 0o077,'missing or unprotected local key')
    token=key.read_text().strip()
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):
            raise ValueError('Loopback redirects disabled')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    header=base64.b64encode(('api:'+token).encode()).decode()
    def query(text,**variables):
        body=json.dumps(dict(query=text,variables=variables)).encode()
        req=urllib.request.Request(url+'/graphql',data=body,headers={
            'Content-Type':'application/json','Authorization':'Basic '+header})
        with opener.open(req,timeout=20) as response:
            obj=json.load(response)
        require(not obj.get('errors'),'local query')
        return obj['data']
    require(query('{viewer {entity}}')['viewer']['entity']==entity,'local account')
    for field in list(os.environ):
        if field.startswith('WANDB_'):del os.environ[field]
    os.environ.update(WANDB_BASE_URL=url,WANDB_API_KEY=token,WANDB_DISABLE_CODE='true',
                      WANDB_DISABLE_GIT='true',WANDB_ERROR_REPORTING='false',WANDB_CONSOLE='off',
                      NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
    import wandb
    settings=wandb.Settings(base_url=url,disable_git=True,_disable_stats=True)
    require(settings.base_url.rstrip('/')==url,'local W&B only')
    return wandb,entity,PROJECT,settings,query


def readback(client,meta):
    _,entity,project,_,query=client
    record=query(QUERY,e=entity,p=project,n=meta['id'])['project']['run']
    if record:
        cfg=json.loads(record['config'])
        for k in ('experiment_id','comparison_suite','method','seed','data_sha256'):
            require(cfg[k]['value']==meta['config'][k],meta['id']+' '+k)
        require(record['displayName']==meta['name'] and set(meta['tags'])<=set(record['tags']),meta['id'])
    return record


def publish(client,meta,rows):
    wandb,entity,project,settings,_=client
    name=meta['id']
    receipt=DEST/(name+'.json')
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        require(saved['sha']==meta['config']['data_sha256'] and saved['length']==len(rows),name)
        return
    lock=receipt.with_suffix('.lock')
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if receipt.exists():return
        status=readback(client,meta)
        if not status or status['state']!='finished' or status['historyLineCount']<len(rows):
            with wandb.init(project=project,entity=entity,mode='online',dir=str(ROOT/'logs'),
                            settings=settings,save_code=False,resume='allow',**meta) as run:
                if meta['job_type']=='train':
                    axis='train/updates' if 'train/transitions' not in rows[0] else 'train/transitions'
                    run.define_metric(axis)
                    run.define_metric('train/*',step_metric=axis)
                else:
                    for sp in ('ID','OOD'):
                        run.define_metric(sp+'/episode')
                        run.define_metric(sp+'/*',step_metric=sp+'/episode')
                for step,row in enumerate(rows):
                    if step>=run.step:run.log(row,step=step)
            for _ in range(12):
                status=readback(client,meta)
                if status and status['state']=='finished' and status['historyLineCount']==len(rows):break
                time.sleep(1)
        require(status and status['state']=='finished' and status['historyLineCount']==len(rows),name)
        tmp=receipt.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(id=name,length=len(rows),sha=meta['config']['data_sha256'],
                                       url=PROJECT_URL+'/runs/'+name)))
        tmp.replace(receipt)
        print('verified',name,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--only')
    args=p.parse_args()
    DEST.mkdir(exist_ok=True)
    entries=sorted(all_runs(),key=lambda r: (r[0]['config']['experiment_id']!='E05',r[0]['job_type']!='eval',r[0]['id']))
    client=None
    for i,(meta,rows) in enumerate(entries):
        if i%args.workers!=args.index or (args.only and args.only!=meta['id']):continue
        if client is None:client=connect()
        publish(client,meta,rows)


if __name__=='__main__':main()
