"""CPU checks for temporal-noise causality and report construction (no W&B)."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
import e68_report as report
from e68_specs import K,N,coupled,first_hit,features,decisions,RHOS,MODES


class Coupling(unittest.TestCase):
    def test_anchoring(self):
        rng=np.random.default_rng(42)
        noise=rng.normal(size=(N,K+1,32)).astype('f')
        first=np.arange(N)%(K+1)
        pre=np.arange(K)<=first[:,None]
        for rho in RHOS.values():
            x=coupled(noise,first,rho)
            np.testing.assert_array_equal(x[:,:K][pre],noise[:,:K][pre])
            if rho==0:
                np.testing.assert_array_equal(x,noise)
            if rho==1:
                idx=np.minimum(first[:,None],np.arange(K))
                np.testing.assert_array_equal(x[:,:K],noise[np.arange(N)[:,None],idx])
            for k in range(1,K):
                mask=first<k
                want=rho*x[mask,k-1]+np.float32(np.sqrt(1-rho**2))*noise[mask,k]
                np.testing.assert_array_equal(x[mask,k],want)

    def test_no_lookahead(self):
        r=np.zeros((4,K))
        r[[0,1,2],[0,5,19]]=1
        first=first_hit(r)
        np.testing.assert_array_equal(first,[0,5,19,20])
        b=np.full(4,20.)
        c=np.zeros_like(r)
        c[1,5]=21
        l=np.full_like(r,50)
        x=features(first,l,c,b)
        later=np.arange(K)>first[:,None]
        c[later]=0.1
        l[later]=1
        np.testing.assert_array_equal(x,features(first,l,c,b))
        np.testing.assert_array_equal(decisions(first,x,np.ones(6)),
                                      [[True,False,False,False],[True,True,False,False]])

    def test_safety_and_primary_contrasts(self):
        rows=[dict(method=m,reference=r,split=sp,guardrail='met',R=.7,R_low=.2,wins=2)
              for m,r in [('FMHold','GaussianHold'),('DID','Base'),('GaussianGate','GaussianHold')]
              for sp in ('ID','OOD')]
        rows[-1].update(guardrail='exceeded',R=-1)
        self.assertEqual(report.verdict(rows),'passed')
        rows[1].update(R_low=-.05)
        self.assertEqual(report.verdict(rows),'inconclusive')
        rows[0].update(guardrail='exceeded')
        self.assertEqual(report.verdict(rows),'rejected')

    def test_report_offline(self):
        def fake(s,a,kind,sp):
            rng=np.random.default_rng(s)
            data={}
            for mode in MODES:
                r=rng.integers(0,2,size=(N,K))
                later=np.arange(K)>first_hit(r)[:,None]
                nxt=np.arange(K)==first_hit(r)[:,None]+1
                v=dict(cost=r,violation=r,length=1+r,discovered=(r.cumsum(1)>0),
                       post_count=later,post_hits=later*r,next_count=nxt,next_hits=nxt*r,
                       delta_z=r,sigma=r)
                v['return']=r
                if mode in ('Gate','Safe'):
                    v['chose_hold']=later
                data[report.label(a,kind,mode)]=v
            return sp,data
        with TemporaryDirectory() as dest:
            out=Path(dest)
            (out/'registered.md').write_bytes(report.PROTOCOL.read_bytes())
            with patch.object(report,'OUT',out),patch.object(report,'checked',fake),patch.object(report,'report') as fn:
                report.prepare()
                self.assertEqual(len((out/'seeds.csv').read_text().splitlines()),2881)
                self.assertEqual(len(fn.call_args.args[3]),24)
                jobs=list(report.jobs68())
                self.assertEqual(len(set(m['id'] for m,r in jobs)),72)
                self.assertTrue(all(len(r)==K for m,r in jobs))


if __name__=='__main__':
    unittest.main()
