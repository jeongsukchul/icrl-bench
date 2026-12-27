"""Reproduce E173 training indices with the original private generator, without fitting."""
import torch
from length_spec import LENS, SEEDS, FITS, modeldir, out, json


def indices(seed, length, online):
    gen=torch.Generator().manual_seed(seed+7766)
    tasks, attempts, ticks=[],[],[]
    archive=[]
    for t in range(1200):
        if online:
            if t%60==0:
                archive.append(torch.randperm(1024,generator=gen)[:32])
                ids=torch.cat(archive)
            row=torch.randint(len(ids),(64,),generator=gen)
            tasks.append(ids[row])
            attempts.append(row//32)
        else:
            tasks.append(torch.randint(1024,(64,),generator=gen))
            attempts.append(torch.randint(20,(64,),generator=gen))
        ticks.append(torch.randint(length,(64,),generator=gen))
    task,attempt,tick=map(torch.cat,(tasks,attempts,ticks))
    assert len(task)==76800
    prefix=task*20+attempt
    return len(task.unique()),len(prefix.unique()),len((prefix*length+tick).unique())


def render():
    torch.set_num_threads(1)
    rows=['# E173 학습량 검산', '',
          '각 모델은 1,200회 × 64개로 학습했다. 훈련 전용 난수 생성기로 과제·회차·명령 인덱스를 재구성했다. 고유 행은 실제 사용한 인덱스 조합이며 수치상 서로 다른 정답 개수와 다를 수 있다. 추정기는 과제와 회차, 행동 모델은 명령 시점까지 센다.',
          '', '공통 고정 이력은 길이·시드별 1,024과제 × 20회 × L명령으로 한 번 생성했다. 별도 학생 이력은 단계 j에서 32개 과제의 앞 j−1회만 실행해 총 6,080 × L명령이다. 마지막 회차의 입력에 전문가 정답을 붙인다.',
          '', '**구현 범위** · ASTEROID식의 첫 단계에는 빈 이력과 전문가 행동 라벨이 들어간다. 첫 시연 궤적을 이후 입력에 넣지 않는다. 2단계부터 학생의 이력을 새로 수집하고 단계별 32개씩 640개 입력을 누적한다. 마지막 묶음은 마지막 60회 업데이트에만 노출된다. 학습 중 확인값 마스크는 저장하지 않았다. 원 논문의 재현으로 해석하지 않는다.',
          '', '|방법|시드|업데이트|초|지도 대상|라벨 사용 횟수|고유 과제|고유 행|추가 학생 명령|','|---'*9+'|']
    for length in sorted(LENS):
        for seed in SEEDS:
            idx=[indices(seed,length,x) for x in (False,True)]
            for name in FITS:
                m=f'L{length:02d}'+name
                log=json.loads((modeldir(173,seed)/(m+'.json')).read_text())['rows'][-1]
                online=name=='ASTEROID'
                n,prefix,command=idx[online]
                action=name in ('Control','DPT','ASTEROID')
                rows.append(f"|{m}|{seed}|{log['train/updates']}|{log['train/seconds']:.1f}|{'행동' if action else '통로와 목표'}|76800|{n}|{command if action else prefix}|{6080*length if online else 0}|")
    (out(173)/'training.md').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':render()
