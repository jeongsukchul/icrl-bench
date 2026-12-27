"""Recalculate E40 against all sixteen candidate goals and publish diagnostics."""
import csv
import hashlib
import json
import sys
import numpy as np
from results import ROOT, LINK, rid, outdir, write
from e40_data import ES, SEEDS, METHODS, RULES, cases, signatures, check, training

D = outdir('E40')
SPLITS = ('ID','OOD')


def verify(seed):
    f = ROOT/f'raw/E40-{seed}.npz'
    with np.load(f) as raw:
        z = dict(raw)
    assert z['seed']==seed and z['eval_seed']==ES and all(np.isfinite(v).all() for v in z.values())
    x,r = cases()
    for k,v in zip(('x','r','train_x','train_rule','hit'),(x,r,*training(seed,x[0],r)[:3])):
        np.testing.assert_array_equal(z[k],v)
    assert not np.isin(signatures(x[0],r),signatures(z['train_x'],z['train_rule'])).any()
    assert np.array_equal(np.sort(z['shuffle']),np.arange(len(r))) and np.array_equal(r[z['shuffle']],r)
    assert z['vae_loss'].shape==(1000,)
    for m in ('History','VAE','Posterior'):
        assert z[m+'_loss'].shape==(600,)
    # Direct likelihood product rather than visit exponentiation.
    w = np.ones((len(r),16))
    w[r>0,:4] = 3
    w[r>0,8:12] = 3
    for cell in x[0].T:
        w[np.arange(len(r)),cell] *= np.where(r==2,.4,0.)
    p = w[:,8:].sum(1)/w.sum(1)
    np.testing.assert_allclose(p[::2]+p[1::2],1)
    remain = (w>0).reshape(len(r),2,8).sum(2)
    # Count always counts never-visited cells even when false negatives are possible.
    for i in np.flatnonzero(r==2):
        remain[i] = [8-len(set(a[a//8==s])) for a in [x[0,i]] for s in (0,1)]
    for name,action in [('Clock',np.zeros_like(p)),('Count',remain[:,1]>remain[:,0]),('Exact',p>.5)]:
        z[name] = np.stack((action,action))
    result = {}
    for m in METHODS:
        right = z[m]>0
        assert right.shape==(2,len(r))
        success = np.where(right,p,1-p)
        both = (right==(p>.5)).reshape(2,3,128,2).all(-1)
        result[m] = np.stack([success.reshape(2,3,256).mean(2),both.mean(2)],-1)
    return z,result


def jobs40():
    for seed in SEEDS:
        z,res = verify(seed)
        for m in METHODS:
            trained = m in ('History','VAE','Posterior')
            rows = []
            if trained:
                for i,v in enumerate(z[m+'_loss'].reshape(12,50).mean(1)):
                    rows.append({'train/updates':(i+1)*50,'train/bc':float(v)})
            if m=='VAE':
                for i,v in enumerate(z['vae_loss'].reshape(20,50).mean(1)):
                    rows.append({'pretrain/updates':(i+1)*50,'pretrain/reconstruction_kl':float(v)})
            row = {}
            for a,split in enumerate(SPLITS):
                row[split+'/episode']=1
                for b,rule in enumerate(RULES):
                    for c,metric in enumerate(('success','paired')):
                        row[f'{split}/{rule}_{metric}']=float(res[m][a,b,c])
                row[split+'/primary_success']=float(res[m][a,1:,0].mean())
            rows.append(row)
            config = dict(experiment_id='E40',comparison_suite='family-1218-E40',comparison_variable='method',
                          baseline='History',method=m,seed=seed,eval_seed=ES,task='Two-region',attempt=1,
                          pairs_per_rule=128,history_length=8,updates=600 if trained else 0,
                          pretrain_updates=1000 if m=='VAE' else 0,batch=128,source='VAE' if m=='Swap' else m,
                          training_budget='offline 32768 histories, failures only for BC',
                          data_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
            yield dict(id=rid('E40',m,seed),name=f'E40 · {m} · s{seed}',job_type='diagnostic',
                       group='E40 · Two-region',config=config,
                       tags=['family-1218','two-region','icrl-comparison','E40',m]),rows


def upload():
    import publish as wb
    wb.ROOT=ROOT
    wb.DEST=ROOT/'reports/wandb'
    client=wb.connect()
    client[0].require('core')
    for meta,rows in jobs40():
        wb.publish(client,meta,rows)


def collect():
    check()
    by = [verify(seed)[1] for seed in SEEDS]
    a = {m:np.stack([s[m] for s in by]) for m in METHODS}
    scores = {m:t[:,1,1:,0].mean(1) for m,t in a.items()}
    gain = scores['VAE']-scores['History']
    swap = scores['VAE']-scores['Swap']
    verdict = '미결'
    if gain.mean()>=.02 and min(gain)>0 and swap.mean()>=.01:
        verdict = '이동 과제 재검증 후보'
    elif max(gain)<=0:
        verdict = '이 설정의 VAE 우위 기각'
    lines = [f'# E40 · Two-region Darkroom · {verdict}','',
             f'1차 OOD 가중·반복 조건 동일 가중. VAE−History {100*gain.mean():+.3f}%p, VAE−Swap {100*swap.mean():+.3f}%p. 시드별 VAE−History '+', '.join(f'{100*x:+.3f}' for x in gain)+'%p.',
             '', '평가 시드 2026122440. 각 조건 128개 좌우 쌍, 분할별 768개 이력. ID의 방문 순서를 OOD에서 구역별로 묶었다. 동일 8번의 실패 후 한 번의 선택을 채점했다. 표는 목표 16개를 적분한 성공 확률과 양쪽 모두 최적인 쌍의 비율(%)이다. 누적 주행, 비용, 예산은 정의하지 않았다.',
             '', 'Clock은 좌측 고정, Count는 미방문 수, Exact는 수식으로 선택한다. History는 이력 Transformer, VAE는 관측 보상 복원 토큰 추가, Swap은 동일 VAE 정책에서 토큰을 규칙 내 섞은 대조, Posterior는 계산한 16칸 사후확률을 추가한 학습 정책이다. 세 정책은 같은 공개 정보 기반 Teacher의 최적 선택을 모방한다. 실제 목표를 감독 신호로 쓰지 않는다.']
    with (D/'by_seed.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['seed','method','split','rule','success','paired'])
        for i,sp in enumerate(SPLITS):
            lines += ['',f'## {sp}','','|방법|균일 성공 / 쌍|가중 성공 / 쌍|반복 성공 / 쌍|가중·반복 성공|','|---|---:|---:|---:|---:|']
            for m,t in a.items():
                for s,data in zip(SEEDS,t):
                    for j,rule in enumerate(RULES):
                        w.writerow([s,m,sp,rule,*data[i,j]])
                v=t[:,i].mean(0)*100
                lines.append('|'+m+'|'+''.join(f'{b:.3f} / {c:.2f}|' for b,c in v)+f'{v[1:,0].mean():.3f}|')
    lines += ['', '[시드별 결과](E40/by_seed.csv) · [등록 원문](E40/registered.md) · [로컬 W&B]('+LINK+')',
              '', 'E40 그룹을 필터링하고 method로 묶는다. OOD/primary_success, ID/Weighted_success, OOD/Repeat_paired, train/bc를 비교한다. 학습 가로축은 train/updates다.']
    for m in METHODS:
        lines.append('- '+m+' '+ ' '.join(f'[s{s}]({LINK}/runs/{rid("E40",m,s)})' for s in SEEDS))
    text='\n'.join(lines)+'\n'
    (D/'draft.md').write_text(text)
    hashes = {f'E40-{s}.npz':hashlib.sha256((ROOT/f'raw/E40-{s}.npz').read_bytes()).hexdigest() for s in SEEDS}
    write(D/'check.json',verdict=verdict,runs=len(list(jobs40())),sha256=hashes)
    print(text.split('[시드별')[0])


if __name__=='__main__':
    {'collect':collect,'upload':upload}[sys.argv[1]]()
