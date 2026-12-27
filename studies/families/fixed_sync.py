import subprocess as sub, os, sys
from fixed_trial import *
HOST='sukchul@SERVER_ADDRESS'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=12','-o','ServerAliveCountMax=2','-S',os.getenv('ICRL_SSH_SOCKET','/tmp/crax20m-ssh.DBtewcUn/connection'),'-p','7777']
HOME='icrl_fixed_20261221'
B=str(ROOT.relative_to(REPO))
def remote(command):return SSH+[HOST,'cd '+HOME+' && '+command]
def sync():
    files={PLAN.relative_to(REPO).as_posix()}
    for i in (242,243,244):
        files.update(guard(i)['files'])
        files.update([B+f'/reports/E{i}/'+x for x in ['manifest.json','registered.md']])
    files.update('studies/families/'+q for q in ['fixed_a6000.sh','common.py','cross_suite.py','cross_recheck.py','cross_success.py','prefix_run.py','prefix_spec.py','parity_spec.py'])
    sub.run(SSH+[HOST,f'umask 077; mkdir -p {HOME}/{B}/raw {HOME}/research'],check=True,timeout=30)
    sub.run(['rsync','-a','--timeout=60','--files-from=-','-e',' '.join(SSH),'./',HOST+':'+HOME+'/'],input='\n'.join(sorted(files))+'\n',text=True,check=True,timeout=180,cwd=REPO)
    print('synchronized',len(files),'files')
def pull(i,m):
    c=guard(i)
    files=[path(i,m,*q).name for q in pairs(c)]
    stage=out(i)/'incoming'/m
    stage.mkdir(parents=True,exist_ok=True)
    h=sub.check_output(remote(f'cd {B}/raw && sha256sum '+' '.join(files)),text=True,timeout=30)
    hashes={s.split()[1]:s.split()[0] for s in h.splitlines()}
    sub.run(['rsync','-a','--timeout=45','--files-from=-','-e',' '.join(SSH),HOST+':'+HOME+'/'+B+'/raw/',str(stage)+'/'],input='\n'.join(files)+'\n',text=True,check=True,timeout=90)
    for f in files:
        assert digest(stage/f)==hashes[f]
        dst=ROOT/'raw'/f
        if dst.exists():assert digest(dst)==hashes[f]
        else:(stage/f).replace(dst)
if __name__=='__main__':sync()
