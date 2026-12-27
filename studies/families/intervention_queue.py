"""Return only registered, tested and dependency-ready work to the shared dispatcher."""
from intervention_spec import *
def ready(i,s,m):
    e=BASE[i]
    if not (out(i)/'tested').exists():return False
    if i in P0:
        kind='FM' if m.startswith('FM') else 'Gaussian'
        ref=source(i,kind)
        if not all(raw(ref,s,kind,sp).exists() for sp in splits(e)):return False
        return m.endswith('Mean') or (modeldir(i,s)/(kind+'.validated')).exists()
    if not all(raw(e,s,ref,sp).exists() for sp in splits(e) for ref in ('DPT','ASTEROID')):return False
    if m in ('FixedFull','Recover'):return True
    if i==200 and not (modeldir(i,s)/'recovered/verified.json').exists():return False
    return m=='Curriculum' or all(raw(i,s,'Curriculum',sp).exists() for sp in splits(e))
def work(lines,pids,busy):
    new=[]
    for i in [199,196,200,197,201,198]:
        guard(i)
        todo=[]
        finished=0
        active=[]
        failed=[]
        ms=(('Recover',) if i==200 else ())+arms(i)
        for j,m in enumerate(ms,1):
            for s in SEEDS:
                tag=f'E{i}-{100*j+s}'
                if m=='Recover':
                    if (modeldir(i,s)/'recovered/verified.json').exists():continue
                elif all(raw(i,s,m,sp).exists() for sp in splits(BASE[i])):
                    finished+=1
                    continue
                stat=busy(tag,pids)
                if stat=='running':active.append(f'{m}-{s}')
                elif stat!='pending':failed.append(f'{m}-{s}')
                elif ready(i,s,m):todo.append((tag,str(i),m))
        lines.append(f'|E{i} {label(i)}|{finished}/{3*len(arms(i))}|{", ".join(active)}|{", ".join(failed)}|{len(todo)} ready|')
        new.extend(todo)
    return new
