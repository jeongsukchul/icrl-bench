import unittest,itertools
import door_pairing_finish as f
from door_pairing import torch,np,choose,Average

class TestPairing(unittest.TestCase):
    def test_expected_permutation(self):
        torch.manual_seed(260)
        for n in (1,2,4,5):
            p=torch.randn(4,n,12,dtype=torch.float64)
            y=torch.randn(n,12,dtype=torch.float64)
            full=torch.stack([(p-y[list(ix)]).square().mean((1,2)) for ix in itertools.permutations(range(n))]).mean(0)
            self.assertEqual(choose(p,y),int(full.argmin()))
            torch.testing.assert_close(full,(p-y.mean(0)).square().mean((1,2))+y.var(0,unbiased=False).mean())
    def test_actions(self):
        rng=np.random.default_rng(260)
        for name in f.NEW:
            agent=Average(42,name)
            for n in (0,1,3,19):
                x=rng.normal(size=44).astype('f')
                h=rng.normal(size=(19,62)).astype('f')
                action=agent(x,h,n)
                self.assertEqual(action.shape,(6,))
                if n<2:self.assertEqual(agent.trace[-1],agent.paired[-1])
                self.assertEqual(agent.trace[-1][1],f.hashlib.sha256(action.tobytes()).hexdigest())
    def test_threshold(self):
        div={(g,k):1 for g in f.GENERATORS for k in ('ID','OOD')}
        def stat(m):return np.full((3,170,20),float(m.endswith('Verify')))
        self.assertTrue(f.assess(stat,div)[0].startswith('candidate common mechanism of paired scoring'))
        self.assertIn('stop the +5%p claim',f.assess(lambda m:stat('FM'),div)[0])
if __name__=='__main__':unittest.main()
