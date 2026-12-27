"""Post hoc decomposition. Do not use it to change the registered endpoint."""
from e50_report import *
from e50_summary import interval

def parts(sp,reset):
    rows=[]; variables={}
    for family in ('fm','gaussian'):
        values=[verify(s,family,sp,reset)[0] for s in SEEDS]
        for m in ARMS[family]:
            r=np.stack([v[m]['return'] for v in values])
            c=np.stack([v[m]['cost'] for v in values])
            v=np.stack([v[m]['violation'] for v in values])
            prior=r.cumsum(2)-r>0
            first=r.any(2)
            M=prior.sum(2).mean()
            p=r[prior].mean()
            D=first.mean()
            R=r.sum(2).mean()
            np.testing.assert_allclose(R,D+M*p)
            variables[m]=(D,M,p,r.sum(2),c.mean(2),v.mean(2))
    for a,b in [('FMZ','GaussianZ'),('FMZ','FMReplay'),('GaussianZ','GaussianReplay'),
                ('FMZ','FMHold'),('FMHold','GaussianHold')]:
        t,x,p,r,c,v=variables[a]
        s,y,q,rr,cc,vv=variables[b]
        decomp=[t-s,(x-y)*(p+q)/2,(x+y)*(p-q)/2]
        np.testing.assert_allclose((r-rr).mean(),sum(decomp),atol=1e-10)
        lo,hi=interval((r-rr).mean(0))
        rows.append(dict(reset=reset,split=sp,method=a,reference=b,delta=(r-rr).mean(),lo=lo,hi=hi,
            delta_C=(c-cc).mean(),delta_V_pp=(v-vv).mean(),D=t,D_ref=s,M=x,M_ref=y,p=p,p_ref=q,
            first_term=decomp[0],opportunity_term=decomp[1],conversion_term=decomp[2]))
    return rows
if __name__=='__main__':
    records=[]
    for reset,sp in product(RESETS,SPLITS):
        if all(raw(s,a,sp,reset).exists() for s,a in product(SEEDS,('fm','gaussian'))):
            records.extend(parts(sp,reset))
    for x in records:
        print(x['reset'],x['split'],x['method'],x['reference'],*[round(float(x[k]),4) for k in
                                    ('delta','lo','hi','first_term','opportunity_term','conversion_term','p','p_ref')])
    if len(records)==20:csvout(OUT/'posthoc.csv',records)
