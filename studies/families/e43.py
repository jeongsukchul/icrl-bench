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
    lines=['# E43 · 같은 평균·분산의 통제 과제 · 대조 통과','',
           '숨은 좌표를 한 번 맞힐 확률(%)이다. 마지막 열은 세 조건에서 공통인 음의 제곱오차 기대값이다.',
           '', '|입력|비트 오류 0%|오류 20%|오류 50%|제곱오차 보상|','|---|---:|---:|---:|---:|']
    for i,m in enumerate(METHODS):
        lines.append('|'+m+'|'+''.join(f'{100*t:.4f}|' for t in v[:,i,0])+'−1.00|')
    lines += ['', '좌표 −2부터 2까지의 5개 값, 공개 비트 두 경우, 세 오류율과 표본의 짝수 개수를 완전 열거했다. 표본은 공개 비트를 고정한 상태에서 참 목표와 독립이다. Draw는 표본 수별 최적 판독기이며 유한 표본 최빈값과 다르다. 학습·평가 시드 없음. s00은 열거 식별자다. 별도 주행이나 안전 비용은 없다.',
              '', '오류가 없으면 짝수 조건의 최적 행동은 0, 홀수는 ±1이다. 각 조건의 평균은 0, 분산은 1이다. 두 조건을 구별하지 못하는 모멘트 입력 대비 Full의 이득은 25%p다. 공개 비트를 읽는 Cue도 Full과 같다. 이 과제의 양성 결과가 FM이나 별도 토큰 정책의 필요성을 뜻하지 않는다. 모멘트는 좌표 기준이다. one-hot 평균은 모든 확률을 담는다.',
              '', 'W&B 가로축 error, 세로축 hit 및 quadratic_reward.']
    report('E43',lines,'통제 통과',[PATH],jobs43)


if __name__=='__main__':
    collect()
