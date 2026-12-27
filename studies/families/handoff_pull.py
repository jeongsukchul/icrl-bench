"""Pull only atomically completed E233 A6000 arms. Never overwrite V100 results."""
import os, json, subprocess, time, fcntl
from seed_handoff import D, PLAN, ROOT, REPO, ES, SEEDS, SPLITS, cell, guard, digest, log, jobs, dest
from handoff_report import read
stage=D/'a6000'
stage.mkdir(exist_ok=True)
HOST='sukchul@SERVER_ADDRESS'
HOME='icrl_e233_20261221'
B='runs/track_a_1215/families_1218'
ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=12','-o','ServerAliveCountMax=2','-S','/tmp/crax20m-ssh.DBtewcUn/connection','-p','7777']
def remote(command):
    return subprocess.check_output(ssh+[HOST,'cd '+HOME+' && '+command],text=True,timeout=40)
def pull():
    args=['rsync','-a','--timeout=45','-e',' '.join(ssh),'--include=/*.log','--include=/*.rc','--include=/runs/','--include=/runs/track_a_1215/',f'--include=/{B}/',f'--include=/{B}/raw/',f'--include=/{B}/raw/E233-*Plus*.npz',f'--include=/{B}/reports/',f'--include=/{B}/reports/E233/',f'--include=/{B}/reports/E233/identity-*.json','--exclude=*',HOST+':'+HOME+'/',str(stage)+'/']
    subprocess.run(args,check=True,timeout=65)
def verify(m):
    proto=guard()
    names=[(j,sp,dest(*j,sp)) for j in jobs() for sp in SPLITS if j[1]==m and j[0]!=j[3]]
    assert len(names)==12
    marker=stage/B/'reports/E233'/('identity-'+m+'.json')
    if not marker.exists():return False
    assert json.loads(marker.read_text())==dict(method=m,protocol=proto,seed=42,split='ID',source=digest(cell(214,42,m,m,'ID')))
    import handoff_report
    def incoming(*args):return stage/B/'raw'/dest(*args).name
    for j,sp,path in names:
        if path.exists():continue
        tmp=incoming(*j,sp)
        if not tmp.exists():continue
        original=handoff_report.dest
        try:
            handoff_report.dest=incoming
            read(j,sp,proto)
        finally:handoff_report.dest=original
        assert digest(tmp)==remote(f'sha256sum {B}/raw/{tmp.name}').split()[0]
        if not (D/marker.name).exists():os.link(marker,D/marker.name)
        if not path.exists():os.link(tmp,path)
        log(f'E233 A6000 verification · {path.name} · history hash, budget, environment and remote file hash match')
    return all(p.exists() for j,sp,p in names)
def main():
    arms={'ASTEROID','FM'}
    failures=0
    while arms:
        try:guard()
        except SystemExit:
            remote('touch PAUSE')
            return
        try:
            pull()
            for m in sorted(arms):
                if verify(m):
                    arms.remove(m)
                    log(f'E233 {m} · A6000 split verification finished')
                elif (stage/f'{m}.rc').exists():
                    arms.remove(m)
                    log(f'E233 {m} · device match check or run incomplete. Results not adopted before confirmation. Original V100 assignment kept.')
            failures=0
        except (subprocess.SubprocessError,OSError) as exc:
            failures+=1
            if failures>=5:raise
        if arms:time.sleep(15)
if __name__=='__main__':
    with (stage/'pull.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
