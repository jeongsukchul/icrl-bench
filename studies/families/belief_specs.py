"""Frozen E55+ task budgets. N,K,H,L, hidden size, action count, max return."""
from common import REPO, ROOT
SPECS = {
 'E55': ('Room10',20,40,100,100,2,5,4000),
 'E56': ('Room20',80,40,200,200,2,5,8000),
 'E57': ('Room40',320,40,400,400,2,5,16000),
 'E58': ('Alchemy',1536,10,2,10,9,6,150),
 'E59': ('DarkPoint',256,20,75,128,18,2,20),
 'E60': ('XLand',256,20,243,81,64,6,20),
 'E62': ('Alchemy Teacher',1536,10,2,10,32,6,150),
 'E61': ('Push',50,10,500,100,2,4,50000),
}
SEEDS=(42,43,44)
FITS=('VAE','PointFit','Gaussian','FM')
PROTOCOL=REPO/'research/protocols/20261219_belief_student.md'
def fits(e):
    return ('PointFit','Gaussian','FM') if e=='E62' else FITS
def methods(e):
    if e=='E62':
        return ('Point','Gaussian1','Gaussian8','FM1','FM8','Exact8')
    return ('DPT','HT','Point','Gaussian1','Gaussian8','FM1','FM8')+(('Exact8',) if e<='E58' else ())
def estimator(m):
    return {'HT':'VAE','Point':'PointFit','Gaussian':'Gaussian','FM':'FM'}.get(m.rstrip('18'))
def es(e):
    # E62 is a paired re-run on the exact E58 evaluation worlds and keys.
    return 2026122458 if e=='E62' else 2026122400+int(e[1:])
def base(e,s):return ROOT/f'models/{e}/s{s}'
def raw(e,s,m,sp):return ROOT/f'raw/{e}-{s}-{m}-{sp}.npz'
