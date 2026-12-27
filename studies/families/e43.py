"""Analytic decision value of a finite sample of independent hypotheses."""
from math import comb
import numpy as np
from shape_publish import ROOT, write, report, package

PATH=ROOT/'raw/E43-0.npz'
METHODS=('Moment','Full','Cue','Draw1','Draw4','Draw16','Draw64')
ERRORS=np.array([0.,.2,.5])


def enumerate_values():
    x=np.arange(-2,3)
    prior=np.array([1,4,6,4,1])/16.
    utility=np.stack([np.eye(5),-(x[:,None]-x)**2])
    vals=[]
    posts=[]
    for e in ERRORS:
        likelihood=np.where(x%2==0,1-e,e)
        post=2*prior*np.stack([likelihood,1-likelihood])
        posts.append(post)
        pay=np.einsum('c x,u a x->c u a',post,utility)
        values=[pay.mean(0).max(-1),pay.max(-1).mean(0)]
        # Cue-only acts at the best of the central and the left odd position.
        values.append(pay[:,:,[1,2]].max(-1).mean(0))
        for n in (1,4,16,64):
            k=np.arange(n+1)
            p=np.array([[1-e],[e]])
            weights=np.array([float(comb(n,j)) for j in k])*p**k*(1-p)**(n-k)
            close(weights.sum(-1),1)
            q=np.einsum('ck,cua->kua',weights*.5,pay)
            values.append(q.max(-1).sum(0))
        vals.append(values)
    return np.array(posts), np.array(vals)


def verify():
    from scipy.stats import binom
    from functools import partial
    close=partial(np.testing.assert_allclose,rtol=0,atol=1e-10)
    with np.load(PATH) as z:
        p,v=z['post'],z['values']
        assert tuple(z['methods'])==METHODS and np.array_equal(z['errors'],ERRORS)
    x=np.arange(-2,3)
    close(p@x,0,atol=1e-12)
    close(p@(x*x),1)
    close(p.sum(-1),1)
    close(v[:,:,1],-1,atol=1e-12)
    close(v[:,0,0],.375)
    close(v[:,1],v[:,2])
    close(v[-1,:,0],.375)
    assert abs(v[0,1,0]-v[0,0,0]-.25)<1e-10 and v[1,5,0]>v[1,3,0]
    # Directly compare unconditional payoffs at x=0 and a single odd point for each observation count.
    for i,e in enumerate(ERRORS):
        for j,n in enumerate((1,4,16,64),3):
            obs=np.arange(n+1)
            a,b=binom.pmf(obs,n,1-e),binom.pmf(obs,n,e)
            even=.375*((1-e)*a+e*b)
            odd=.25*(e*a+(1-e)*b)
            assert abs(v[i,j,0]-np.maximum(even,odd).sum())<1e-10
    return v


def jobs43():
    v=verify()
    for j,m in enumerate(METHODS):
        rows=[dict(error=float(e),hit=float(v[i,j,0]),quadratic_reward=float(v[i,j,1])) for i,e in enumerate(ERRORS)]
        yield package('E43','Equal moments','Moment',m,0,rows,analytical=True,task='Parity',eval_seed='none')


def collect():
    assert not PATH.exists()
    post,v=enumerate_values()
    write(PATH,post=post,values=v,errors=ERRORS,methods=np.array(METHODS))
    v=verify()
    lines=['# E43 · Control task with equal mean and variance · control passed','',
           'Probability (%) of hitting the hidden coordinate in one try. The last column is the expected negative squared error, common to the three conditions.',
           '', '|Input|Bit error 0%|Error 20%|Error 50%|Squared-error reward|','|---|---:|---:|---:|---:|']
    for i,m in enumerate(METHODS):
        lines.append('|'+m+'|'+''.join(f'{100*t:.4f}|' for t in v[:,i,0])+'−1.00|')
    lines += ['', 'Five coordinate values from −2 to 2, two cases of the public bit, three error rates and the even count of the samples were fully enumerated. Samples are independent of the true goal with the public bit held fixed. Draw is the optimal readout per sample count and differs from the finite-sample mode. No training or evaluation seeds. s00 is the enumeration identifier. No separate rollouts or safety cost.',
              '', 'With no error, the optimal action is 0 under the even condition and ±1 under the odd one. Each condition has mean 0 and variance 1. The gain of Full over the moment input, which cannot distinguish the two conditions, is 25%p. Cue, which reads the public bit, also equals Full. A positive result on this task does not imply the need for FM or a separate token policy. Moments are in coordinate terms. The one-hot mean carries all probabilities.',
              '', 'W&B x-axis error, y-axis hit and quadratic_reward.']
    report('E43',lines,'control passed',[PATH],jobs43)


if __name__=='__main__':
    collect()
