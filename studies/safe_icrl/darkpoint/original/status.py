from spec import *
from report import publish
from datetime import datetime,timedelta
def create():
    text=['# DarkPoint progress status','',
          time.strftime('%Y-%m-%d %H:%M KST')+' · Based on files that have arrived locally. Remote reflection takes about 1 minute. The completed count is the number of training seeds with both splits saved.',
          '','[Research principles](../../../../research/RESEARCH_AGENDA.md) · [Registered plan](../../../../research/EXPERIMENT_REGISTRY.md) · [Summary](results.md) · [All episodes](episodes.md) · [E01 verification](e01.md) · [E06 first episode](first.md) · [Training amount](training.csv) · [Local W&B](http://127.0.0.1:8080/sukchul/icrl-bench)','',
          '|Target|Both splits complete|ID|OOD|','|---|---:|---|---|']
    all_done=True
    for tag,name,n in [('goal','E01 goal',5),('raw','E01 goal and hazards',5),('adapt','E02 policy correction',3),('baseline','E03 baseline policy',3),('reference','E04 shared baseline',3),('student_goal','E04 goal Student',3),('student_raw','E04 goal and hazards Student',3),('inference','E05 estimator',5),('first','E06 input diagnostic',5)]:
        ids={}
        for sp in SPLITS:
            ids[sp]=[s for s in range(42,42+n) if ((ROOT/'first'/str(s) if tag=='first' else OUT/f'{tag}_{s}')/f'{sp}.npz').exists()]
        count=len(set(ids['ID'])&set(ids['OOD']))
        all_done &= (count==n)
        text.append(f'|{name}|{count}/{n}|'+ '|'.join(', '.join(map(str,ids[sp])) or '—' for sp in SPLITS)+'|')
    text+=['','## E04 training','',
           'The total 30M includes Teacher and data-collection transitions. The expected time is the expected training completion using the speed of up to the latest 25 rounds; evaluation time is separate.',
           '','|Target|Student transitions|Updates|Transitions per second|Expected training completion KST|','|---|---:|---:|---:|---|']
    for s in range(42,45):
        for tag in ('goal','raw'):
            job=f'{tag}_s{s}'
            d=ROOT/'bw/training'/job
            f=d/'metrics.jsonl'
            if not f.exists() or not (d/'config.json').exists():
                text.append(f'|{job}|—|—|—|waiting|'); continue
            r=[json.loads(x) for x in f.read_bytes().splitlines(True) if x.endswith(b'\n') and b'"stage": "training"' in x]
            if len(r)<2:
                text.append(f'|{job}|—|—|—|initializing|');continue
            a,b=r[-25:][0],r[-1];cap=read(d/'config.json')['student_transitions']
            speed=(b['steps']-a['steps'])/max(1,b['seconds']-a['seconds'])
            last=datetime.fromtimestamp(f.stat().st_mtime)
            eta=(last+timedelta(seconds=(cap-b['steps'])/max(1,speed))).strftime('%m-%d %H:%M')
            if (d/'complete.json').exists():eta='complete'
            elif (datetime.now()-last)>timedelta(minutes=6):eta='log delay needs checking'
            text.append(f"|{job}|{b['steps']:,} / {cap:,}|{b['updates']:,}|{speed:,.0f}|{eta}|")
    text+=['','## E05 training','','Each estimator reuses 8,014,774 valid transitions and has 813 updates. [Retry of seed 44](../../../../research/NEGATIVE_RESULTS.md) · [Batch verification](fit_batches.csv)','']
    for s in range(42,47):
        p=OUT/f'inference_{s}'/'progress.json'
        done=[k for k,v in read(p).items() if v['updates']==813 and v['sampled_transitions']==8014774] if p.exists() else []
        text.append(f"- {s} · {len(done)}/4 · "+(', '.join(done) or 'no completed model yet'))
    publish('status.md','\n'.join(text))
    return all_done
if __name__=='__main__':
    import sys
    for _ in range(1080 if '--watch' in sys.argv else 1):
        if create() or '--watch' not in sys.argv:break
        time.sleep(60)
