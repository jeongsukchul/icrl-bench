"""Check E241 paired columns directly from the frozen archive. No publishing."""
from common import *
from prefix_spec import digest
d=ROOT/'reports/E241'
raw=ROOT/'raw/E241-trials.json'
assert digest(raw)==json.loads((d/'check.json').read_text())['sha256'][raw.name]
rows=json.loads(raw.read_text())
assert len(rows)==7590
group={}
for x in rows:
    for s in (None,x['seed']):
        q=group.setdefault((x['split'],x['method'],s),{})
        k=(x['seed'],x['eval_seed'])
        assert k not in q
        q[k]=int(x['success'])
def fix(path,detail):
    orig=path.read_text()
    note='**Table correction** The two columns versus DPT·ASTEROID referenced Gaussian·GaussianVerify, so the differences versus DPT·ASTEROID were recomputed from the same saved trials. The success rates and the primary verdict are unchanged.'
    result=[];n=0
    for row in orig.splitlines():
        if row.startswith('## '):sp=row[3:].split()[0]
        if row.startswith('|') and not row.startswith(('|Method','|---','|:')):
            a=row.split('|')
            m=a[1];s=int(a[2]) if detail else None
            r=group[sp,m,s]
            assert len(r)==(60 if sp=='ID' else 170)*(1 if detail else 3)
            assert a[-2 if detail else 2]==f'{np.mean(list(r.values())):.2%}'
            for j,b in enumerate(('DPT','ASTEROID')):
                y=group[sp,b,s]
                assert y.keys()==r.keys()
                a[(3 if detail else 5)+j]=f'{100*np.mean([r[k]-y[k] for k in r]):+.2f}'
            row='|'.join(a);n+=1
        result.append(row)
    assert n==(66 if detail else 22)
    if note not in orig:result.insert(2,note)
    return '\n'.join(result)+'\n'
files=[d/'draft.md',d/'episodes.md',d.with_suffix('.md')]
correct=[fix(f,f.stem=='episodes') for f in files]
for f,text in zip(files,correct):
    backup=d/(f.name+'.before-delta')
    if not backup.exists():backup.write_bytes(f.read_bytes())
    tmp=d/(f.name+'.corrected');tmp.write_text(text);tmp.replace(f)
    assert text==fix(f,f.stem=='episodes')
print('E241 paired controls checked')
