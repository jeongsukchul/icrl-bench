"""Descriptive only. Count previously seen goal events at the 640 training queries."""
import hashlib
import numpy as np
from lake_replay import source, read
from parity_spec import *

def run():
    from prefix_run import archive
    from parity_world import make
    lines=['# E210 · 훈련 질의 전에 성공을 한 번이라도 본 경우','',
           '사후 기술 통계. 640개 라벨의 시점보다 앞선 유효 전이에 목표 도달이 있었는지 센다. '
           '현재 정답 행동의 결과 및 이후 전이는 제외했다. E190 고정 자료는 생성 시드로 재구성해 전이 수와 배치 배정을 대조했다. '
           '이 수치는 평가 점수나 인과 효과를 뜻하지 않는다.','','|시드|E190 무작위 행동|E210 ASTEROID|','|---|---:|---:|']
    for s in SEEDS:
        ref=source(s)
        g=make(190,s)
        x,q,y,_,_,end=archive(g)
        original=read(modeldir(190,s)/'Point.coverage')
        assert int(end.sum())==original['available']
        before=after=steps=0
        signature=hashlib.sha256()
        for stage in range(10):
            rng=np.random.default_rng([s,177,stage])
            ids=rng.permutation(g.ntrain)[:64]
            f=rng.random(64)
            episodes=np.rint(q[ids,:,2]*10).astype(int)
            valid=(np.arange(x.shape[1])[None,:]<end[ids,None])&(episodes==stage)
            t=valid.argmax(1)+(f*valid.sum(1)).astype(int)
            def past(tokens,t):
                mask=np.arange(tokens.shape[1])[None,:]<t[:,None]
                assert np.all((tokens[:,:,-2]*mask).sum(1)==stage)
                return int(((tokens[:,:,-1]*mask).sum(1)>0).sum())
            before+=past(x[ids],t)
            with np.load(modeldir(210,s)/f'stage{stage}.npz') as ar:
                after+=past(ar['0'],ar['4'])
                steps+=int(ar['0'][:,:,4:8].sum())
            idx=np.r_[rng.permutation(64)+stage*64,rng.integers(64*(stage+1),size=64*399)]
            rng.shuffle(idx)
            signature.update(ids.tobytes()+idx.tobytes())
        assert signature.hexdigest()==original['assignment']==ref['assignment']
        assert steps==ref['available']
        lines.append(f'|{s}|{before}/640|{after}/640|')
    print(*lines,sep='\n')
    (out(210)/'coverage.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
