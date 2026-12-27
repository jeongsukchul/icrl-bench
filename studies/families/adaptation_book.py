"""Assemble a standalone, read-only adaptation viewer. Do not impute unmeasured diagnostics."""
import json,csv,re,sys,os,math
from collections import defaultdict
from common import ROOT,REPO
import numpy as np
from check_research_queue import inspect
D=REPO/'research/evidence/20261220_adaptation'
R=inspect(REPO)[0]
def link(f):return os.path.relpath(f,D)
def rows(f):return csv.DictReader(f.open())
def save(f,r):
    with (D/f).open('w') as fp:
        c=csv.DictWriter(fp,fieldnames=list(r[0]))
        c.writeheader();c.writerows(r)
def num(v):return float(v) if v not in (None,'NA','—','') else None
def clean(s):return re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s).replace('**','').replace('`','')
def title(e):
    if e=='3D':return 'Phase 3D · DarkPoint 30M'
    return R[e].read_text().splitlines()[0].strip('# ')
def curve(e):
    r=R[e]
    if e=='3D':return r.parent/'G_curves.csv'
    if 'E01'<=e<='E06':return r.parent.parent/'episodes.csv'
    if e in ['E07','E08']:return
    if e in ('E11','E12'):return r.parent/'curves.csv'
    return next((r.parent/e/f for f in ['episodes.csv','curves.csv','seeds.csv'] if (r.parent/e/f).exists()),None)
def usable(e,row):
    m=row.get('method','')
    if 'E01'<=e<='E06':
        return m.startswith({'E01':('goal.','raw.'),'E02':'adapt.','E03':'baseline.','E04':('reference.','student_'),'E05':'inference.','E06':'first.'}[e])
    if e in ('E11','E12'):
        return e=='E12' or row['mode'] in ('ppo','bc','oracle')
    return True
R['3D']=REPO/'runs/darkpoint_phase3cd_1215/general.md'
missing={'E21':'large-scale expansion on hold','E25':'SafeCar verification on hold','E29':'goal-coordinate-only run stopped · 3,720,262 transitions','E61':'Meta-World Push verification pending'}
B={};data=[];index=[];flat=[];diag=[]
for e in ['3D']+[f'E{i:02d}' for i in range(1,76) if i!=70]:
    if e not in R:
        if e in missing:
            index.append(f'|{e}|{missing[e]}|—|')
            B[e]=dict(title=e+' · '+missing[e],comment='no completed verdict',graphs={},excerpt='')
        continue
    r=R[e];text=r.read_text();f=curve(e)
    keylines=text.splitlines()[1:]
    comments=[l for l in keylines if l and not l.startswith(('|','#','[','- ','**Verification complete')) and any(x in l for x in ('rejected','on hold','satisfied','threshold passed','verdict','inconclusive','Supported','Inconclusive','Rejected','primary comparison','evaluation seed','evaluation 2026','training 42'))]
    desc='\n'.join(clean(x)[:340] for x in comments[:5])
    excerpt='\n'.join(clean(l) for l in keylines if not l.startswith(('- [','[Local W&B','**Verification complete','## W&B','## Local W&B')) and 'http' not in l)[:7000]
    b=B[e]=dict(title=title(e),comment=desc,excerpt=excerpt,graphs={},report=link(r))
    vals=defaultdict(list)
    if f:
        for t in rows(f):
            if not usable(e,t) or t.get('seed') in ('mean','all'):continue
            if not any(key in t for key in ('R_sum','cumulative_return')):continue
            sp=t['split']
            name=' · '.join(str(t[key]) for key in ['condition','reset','initial','arm','label','method','mode'] if t.get(key))
            k=int(t.get('k',t.get('episode')))
            values=[num(t.get(v)) for v in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation')]
            if 'R_sum' in t:values=[num(t.get(v)) for v in ('R','C','V_pct','R_sum','C_sum','C_mean','V_prefix_pct')]
            if 'C_avg' in t:values[5]=num(t['C_avg'])
            if values[0] is None:values[0]=num(t.get('reward'))
            if e in ('E59','E63','E61') and values[2] is not None:
                values[2]*=100;values[6]*=100
            if values[0] is None:continue
            vals[sp,name,k].append(values)
    for (sp,m,k),v in sorted(vals.items()):
        a=[float(np.mean(seq)) if seq[0]!=None else None for seq in zip(*v)]
        assert all(x is None or math.isfinite(x) for x in a)
        line=b['graphs'].setdefault(sp,{}).setdefault(m,[])
        assert k==len(line)+1,(e,sp,m,k,len(line))
        if line:assert abs(line[-1][4]+a[0]-a[3])<.003,(e,m,k)
        if a[1] is not None:
            assert a[5] is not None,(e,m,a,f)
            assert abs((line[-1][5] if line else 0)+a[1]-a[4])<.003,(e,m,k)
            assert abs(a[4]/k-a[5])<.003
            assert abs(((line[-1][7] if line else 0)*(k-1)+a[2])/k-a[6])<.003
        line.append([k,*a])
        data.append(dict(experiment=e,split=sp,method=m,k=k,**dict(zip('R C V_pct R_sum C_sum C_mean V_prefix_pct'.split(),a)),source=link(f)))
    if b['graphs']:
        for sp,dd in b['graphs'].items():
            for m,line in dd.items():
                flat.append(dict(experiment=e,split=sp,method=m,K=len(line),R=line[-1][4],C=line[-1][6],V_pct=line[-1][7]))
        info=' · '.join(f'{s} {len(d)} kinds × {max(map(len,d.values()))} episodes' for s,d in b['graphs'].items())
    else:info='original tables and diagnostics'
    index.append(f'|{e}|[{title(e)}]({link(r)})|{info}|')
save('curves.csv',data);save('endpoints.csv',flat)
for i in range(71,76):
    p=ROOT/f'reports/E{i}/diagnostics.csv'
    if not p.exists():continue
    for row in rows(p):diag.append(dict(e=i,**row))
save('diagnostics.csv',diag)
(D/'INDEX.md').write_text('# Index of tasks and original verdicts\n\n[Comparison view](adaptation.html) · [All episodes](curves.csv) · [Final cumulative values](endpoints.csv) · [New diagnostics](diagnostics.csv)\n\nRollout data with episodes are per-training-seed means of the raw data or the reported aggregates. E07·E08 are diagnostics that reuse E05. E11·E12 are shared data. The separately run part of E70 is out of scope. Unmeasured values were not replaced with 0.\n\n|No.|Source|Coverage|\n|---|---|---|\n'+'\n'.join(index)+'\n')
print('entries',len(B),'graphs',sum(bool(x['graphs']) for x in B.values()),len(data),len(flat))
print('no curve',[e for e,b in B.items() if not b['graphs']])
template=(REPO/'studies/families/adaptation.html.in')
if template.exists():
    payload=json.dumps(B,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    (D/'adaptation.html').write_text(template.read_text().replace('/*DATA*/',payload))
