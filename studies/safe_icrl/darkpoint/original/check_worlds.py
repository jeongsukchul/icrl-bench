"""Verify disjoint evaluation sets at full-layout and goal-only levels."""
from spec import *
import csv
def index(x):
    q=np.asarray(x,dtype='<f4').reshape(-1,18)
    return [{v.tobytes() for v in q[:,:n]} for n in (18,2)]
def audit(folder='goal_42',name='maps.csv'):
    data=OUT/folder
    test={}
    for sp in SPLITS:
        with np.load(data/f'{sp}.npz') as f:
            test[sp]=index(f['layouts'])
            assert len(test[sp][0])==N
            bank=index(f['bank_layouts']) if 'bank_layouts' in f else None
    rows=[]
    def add(tag,other):
        row=dict(dataset=tag,count=len(other[0]))
        for sp,x in test.items():
            row[sp+'_layout']=len(x[0]&other[0]);row[sp+'_goal']=len(x[1]&other[1])
            assert not row[sp+'_layout'] and not row[sp+'_goal'],row
        rows.append(row)
    assert not test['ID'][0]&test['OOD'][0] and not test['ID'][1]&test['OOD'][1]
    if bank is not None:add('support_bank',bank)
    for ref in ['goal_42','reference_42','inference_42']:
        if ref==folder:continue
        for sp in SPLITS:
            fn=OUT/ref/f'{sp}.npz'
            if not fn.is_file():continue
            with np.load(fn) as f:add(ref+'_'+sp,index(f['layouts']))
    with np.load(DATA/'data.npz') as f:add('archive',index(f['layout']))
    for sp in SPLITS:
        with np.load(SRC/'output'/f'raw_s42_{sp}.npz') as f:add('prior_'+sp,index(f['layouts']))
    for s in range(42,47):
        for tag in ('goal','raw'):
            d=SRC/f'{tag}_s{s}'/'teacher'
            keys=[set(),set()]
            files=sorted((d/'scenarios').glob('*.json'))
            assert len(files)==read(d/'progress.json')['round']
            for f in files:
                for a,b in zip(keys,index(read(f)['layout'])):a.update(b)
            add(tag+'_'+str(s),keys)
    with (ROOT/'reports'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    note('verified',len(rows),'sets')
if __name__=='__main__':
    for _ in range(120):
        if (OUT/'goal_42/OOD.npz').exists():break
        time.sleep(10)
    audit()
