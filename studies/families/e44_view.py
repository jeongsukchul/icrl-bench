from common import ROOT,json,np
r=ROOT/'reports/E44'
d=json.loads((r/'metrics.json').read_text())
rows=d['rows']
def avg(task,group,method,metric):
    v=[x[metric] for x in rows if (x['task'],x['group'],x['method'])==(task,group,method)]
    assert len(v)
    return float(np.mean(v))
if __name__=='__main__':
 for task in dict.fromkeys(x['task'] for x in rows):
    print(task)
    for g in ['Multi','TestAll','IDAll','OODAll','IDM2','IDM4','IDM8']:
        rr=[x for x in rows if x['task']==task and x['group']==g]
        if not rr:continue
        print(g,' '.join(m+':'+','.join(k+' %.4f'%avg(task,g,m,k) for k in ['tv','energy','distance','mean_failure','response','mean_mismatch','pred_response','swap','invalid'] if k in next(x for x in rr if x['method']==m)) for m in dict.fromkeys(x['method'] for x in rr)))
