from matched_spec import *
from parity_queue import busy
import time

def jobs(pids):
    lines=['# E227–231 · Same-history training and Alchemy diagnostics',time.strftime('%F %T %Z'),'',
        '|Study|Files before verification|Running|Needs checking|Runnable|','|---|---|---|---|---|']
    todo=[]
    running=left=0
    for rank,i in enumerate(BASE):
        c=guard(i)
        done=sum(raw(i,s,m,sp).exists() for s,m,sp in product(c['seeds'],c['methods'],c['splits']))
        total=c['expected_split_files']
        active=[];issues=[];ready=[]
        if i!=231:
            left+=total-done
            for s in c['seeds']:
                for j,m in enumerate(c['fresh'],1):
                    if all(raw(i,s,m,sp).exists() for sp in c['splits']):continue
                    tag=f'E{i}-{j*100+s}'
                    status=busy(tag,pids)
                    if status=='running':active.append(tag)
                    elif status!='pending':issues.append(tag)
                    elif m=='ASTEROID' or (modeldir(i,s)/'history.json').is_file():
                        ready.append((j,s,tag,m))
            running+=len(active)
            for ix,(j,s,tag,m) in enumerate(sorted(ready)):
                todo.append((len(active)+ix,0 if j==1 else 1,(0,done+1,rank),tag,i,'fit',m))
        elif done<total:active.append('check the separate CPU log')
        lines.append(f'|E{i} {label(i)}|{done}/{total}|{", ".join(active)}|{", ".join(issues)}|{len(ready)}|')
    (ROOT/'reports/MATCHED_STATUS.md').write_text('\n'.join(lines)+'\n')
    return todo,running,left
