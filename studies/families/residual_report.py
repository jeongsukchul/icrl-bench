"""Paired measurement, decoder ablation and closed-loop memory intervention."""
from residual_spec import *
import sys,json,itertools
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from shape_publish import package, report
from results import curves
from commit_report import metrics
from functools import lru_cache
titles={127:'판독기 및 성공 위치 대조',128:'행동 손실 분해',129:'성공 위치 기억과 잔여 추정'}
def records(i):
    return json.loads((out(i)/'entries.json').read_text())
def entry(i,e,s,m,rows,kind='diagnostic'):
    b,v={127:('Original','probe_seed'),128:('NoAction','decoder_target'),129:('BasePoint','first_location')}[i]
    m=TASK[e]+m
    meta,_=package('E'+str(i),titles[i],TASK[e]+b,m,s,rows,environment=TASK[e],eval_seed=2026123129 if i==129 else ES,K=20,H=75,trials_per_split=256,retained_history=True,protocol_sha=digest(PLAN),evaluation_protocol=PLAN.name)
    if kind=='train':meta['id']+='fit'
    meta['job_type']=kind
    steps=rows[-1].get('train/updates',0)
    meta['config'].update(comparison_suite='Memory-E'+str(i),comparison_variable=v,updates=steps,training_budget=f'{steps} x 64' if steps else 'frozen')
    meta['tags']+=['full-history',TASK[e],v]
    return meta,rows
def trained(i,e,s,m):
    p=modeldir(i,s)/(TASK[e]+m+'.msgpack')
    info=json.loads(p.with_suffix('.json').read_text())
    assert digest(p)==info['sha'] and digest(PLAN)==info['protocol']
    assert info['rows'][-1]['train/updates']==(4000 if i==127 or m.endswith(('Codec','Readout')) else 2000)
    return entry(i,e,s,m,info['rows'],'train')
def finish(i,lines,paths,jobs,verdict):
    assert len(set(paths))==len(paths)=={127:72,128:72,129:168}[i]
    assert len(set(m['id'] for m,_ in jobs))==len(jobs)
    (out(i)/'entries.json').write_text(json.dumps(jobs,allow_nan=False))
    front=[f'# E{i} · {titles[i]}','',verdict,'',f'모델 42·43·44, 평가 {2026123129 if i==129 else ES}, 분할별 256개 지도, K20 H75, 회차 간 이력 유지. 세 시드가 같은 지도를 공유한다.']
    if i!=129:front+=['고정 이력. 성공한 지도에 조건부인 진단이며 정책 성능 비교가 아니다. HiddenRoute DPTFull 시드 43의 성공 집단은 비어 있다. W&B에서 OOD/mae와 train/loss를 확인한다.']
    report('E'+str(i),front+['']+lines,verdict,paths,lambda:jobs)

def sla(e):return slice(3,4) if e==81 else slice(0,2)
def load(path):
    with np.load(path) as f:return dict(f)
def threshold(e,s,sp):
    with np.load(dest(125,e,s,'RawGaussian',sp)) as f:return .25*f['ASTEROIDFull_stats1'][:,0].mean()
def matched(pred,truth):
    mat=np.abs(pred[...,None,:]-truth[:,None,None,:,:]).mean(-1)
    res=np.empty(mat.shape[:-1])
    for ix in np.ndindex(mat.shape[:2]):
        a,b=linear_sum_assignment(mat[ix])
        res[ix][b]=mat[ix][a,b]
    return res.mean(1)
def fmt(vals):return '|'.join('—' if not np.isfinite(x) else f'{x:.4f}' for x in vals)
def probereport():
    jobs=[]; paths=[]
    lines=['세 판독기 각각의 정답 코드 목표 MAE와 모든 시드 통과 여부. 괄호는 3개 학습 시드 중 통과 개수다.','','|과제|분할|표현|기본|초기화 2|초기화 3|판정|','|'+'---|'*7]
    stats={}
    details=['# 판독기 시드별 정답 목표 오차','','|과제|분할|코드|시드|기본|2|3|한도|','|'+'---|'*8]
    for e,s,v in product(TASK,SEEDS,PROBES):
        for r in (1,2):jobs.append(trained(127,e,s,v+'R'+str(r)))
        rows=[dict(reader=r) for r in range(3)]
        for sp in SPLITS:
            with np.load(dest(126,e,s,v+'Gaussian',sp)) as f:
                c=f['ASTEROIDFull_context']; rec=[f['reconstructed']]
            for r in (1,2):
                p=dest(127,e,s,v+'R'+str(r),sp)
                a=load(p); paths.append(p)
                assert a['protocol']==digest(PLAN) and a['reader']==s+1000+10000*r
                np.testing.assert_equal(a['target'],c)
                rec.append(a['pred'])
            tau=threshold(e,s,sp)
            err=np.abs(np.stack(rec)[:,:,sla(e)]-c[None,:,sla(e)]).mean((1,2))
            assert np.isfinite(err).all()
            stats[e,v,sp,s]=np.r_[err,tau]
            details.append(f'|{TASK[e]}|{sp}|{v}|{s}|'+fmt([*err,tau])+'|')
            for row,x,y in zip(rows,err,rec):
                row[sp+'/mae']=float(x);row[sp+'/limit']=float(tau)
                if e==81:row[sp+'/gate']=float((y[:,:3].argmax(1)==c[:,:3].argmax(1)).mean())
        jobs.append(entry(127,e,s,v,rows))
    for e,sp,v in product(TASK,SPLITS,PROBES):
        a=np.stack([stats[e,v,sp,s] for s in SEEDS])
        ok=(a[:,:3]<=a[:,3:]).sum(0)
        label='안정 통과' if min(ok)==3 else '기준 미달' if max(ok)<3 else '불안정'
        lines.append(f'|{TASK[e]}|{sp}|{v}|'+ '|'.join(f'{x:.4f} ({n})' for x,n in zip(a.mean(0),ok))+f'|{label}|')
    lines+=['','[판독기별 결과](E127/readers.md). 아래는 DarkPoint 첫 성공 위치 MAE와 지도 간 순환 교환 MAE다. 보조 지표는 FM 표본의 위험 중심 MAE로, 매 표본에서 일대일 최적 대응 후 방문·미방문을 나눴다. 방문은 성공 회차까지의 공개 전이 종점 기준이다. 셔플은 다른 지도의 표본으로 같은 정답을 채점한다.','','|분할|이력|시드|n|첫 위치|교환|표현|방문|미방문|전체|셔플|','|'+'---|'*11]
    for sp,src,s in product(SPLITS,SOURCES,SEEDS):
        a=load(out(124)/f'{s}_{sp}_{src}.npz')
        n=len(a['index']); seq=a['seq']; xy=seq[np.arange(n),a['lengths'][:,0],-5:-3]
        goal=a['goal']; d=np.abs(xy-goal).mean(); ds=np.abs(np.roll(xy,1,axis=0)-goal).mean()
        assert np.max(np.linalg.norm(xy-goal,axis=1))<.201
        truth=a['worlds'][a['index'],1:]/1.5
        seen=np.stack([((np.square(x[:l,None,-5:-3]-z).sum(-1))<(.2/1.5)**2).any(0) for x,l,z in zip(seq,a['lengths'][:,1],truth)])
        for v in PROBES:
            with np.load(dest(126,80,s,v+'FM',sp)) as f:
                np.testing.assert_equal(a['index'],f[src+'_index'])
                pred=f[src+'_draws1'][:,0,:,2:].reshape(n,32,8,2)
            dist=matched(pred,truth)
            shuffled=matched(np.roll(pred,1,axis=0),truth)
            lines.append(f'|{sp}|{src}|{s}|{n}|{d:.4f}|{ds:.4f}|{v}|'+fmt([dist[seen].mean(),dist[~seen].mean(),dist.mean(),shuffled.mean()])+'|')
    (out(127)/'readers.md').write_text('\n'.join(details))
    finish(127,lines,paths,jobs,'표현별 정답 판독 한도를 세 초기화에서 각각 검사했다. 판독 실패 조건은 제어기 후보로 채택하지 않는다.')

def paired(rows,seed=ES):
    # Reuse each world's bootstrap weight across the fixed model seeds.
    n=rows.shape[1]
    w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=3000)
    den=w@np.isfinite(rows).astype(float).T
    boot=(w@np.nan_to_num(rows).T)/np.maximum(den,1)
    return np.quantile(boot[(den>0).all(1)].mean(1),[.025,.975])

def ablation():
    jobs=[];paths=[];data={}
    ast='ASTEROIDFull'
    for e,s in product(TASK,SEEDS):
        for v in NEW:
            for k in ('Codec','Readout',*HEADS):
                jobs.append(trained(128,e,s,v+k))
        for h,v in product(HEADS,(*ALL,'Std','AE')):
            rows=[{'phase':1}]
            for sp in SPLITS:
                tag=128 if v in NEW else 125 if v in ('Std','AE') else 126
                file=dest(tag,e,s,v+h,sp)
                f=load(file)
                if tag==128:
                    paths.append(file)
                    assert f['protocol']==digest(PLAN) and f['eval_seed']==ES and f['seed']==s
                c=f[ast+'_context']
                oracle=np.abs(f['reconstructed'][:,sla(e)]-c[:,sla(e)]).mean()
                rows[0][sp+'/oracle']=float(oracle)
                for src in SOURCES:
                    ix=f[src+'_index']
                    x=f[src+'_draws1'][:,0]
                    assert x.shape==(len(ix),32,c.shape[1]) and np.isfinite(x).all()
                    if tag==128:
                        ref=dest(126,e,s,'JointC'+h,sp)
                        with np.load(ref) as a:
                            for k in (src+'_index',src+'_prefix_hash',src+'_context','query','teacher'):
                                np.testing.assert_equal(a[k],f[k])
                        np.testing.assert_equal(f[src+'_step2000'],f[src+'_stats1'])
                    d=np.abs(x-c[ix,None])
                    mae=d[:,:,sla(e)].mean((1,2))
                    aux=((x[:,:,:3].argmax(-1)==c[ix,None,:3].argmax(-1)).mean(1) if e==81 else d[:,:,2:].mean((1,2)))
                    joint=((x[:,:,:3].argmax(-1)==c[ix,None,:3].argmax(-1))&(d[:,:,3]<.115)).mean(1) if e==81 else np.full(len(ix),np.nan)
                    a=f[src+'_stats1']
                    np.testing.assert_allclose(a[:,0],mae,atol=2e-6)
                    np.testing.assert_allclose(a[:,7],aux,atol=2e-6)
                    action=np.full(len(ix),np.nan)
                    if tag!=125:
                        action=np.abs(f[src+'_actions']-f['teacher'][ix,None]).mean((1,2,3))
                        np.testing.assert_allclose(a[:,10],action,atol=2e-6)
                    arr=np.full((256,6),np.nan)
                    arr[ix]=np.c_[mae,aux,joint,action,a[:,3],a[:,2]]
                    data[e,src,h,v,sp,s]=(arr,oracle,oracle<=threshold(e,s,sp))
                    for j,k in enumerate(('mae','aux','joint','action','crps','mask_delta')):
                        if len(ix) and np.isfinite(arr[ix,j]).all():
                            rows[0][sp+'/'+src+'/'+k]=float(arr[ix,j].mean())
                            if src==ast and j==0:rows[0][sp+'/mae']=float(mae.mean())
            if v in NEW:jobs.append(entry(128,e,s,v+h,rows))
    lines=['주대조는 ASTEROIDFull 첫 성공 회차 종료 시 FM의 목표 MAE다. C는 좌표와 사건, D는 C+절대행동, E는 C+행동차이. 나머지 계수 고정. A=Coord, B=Event, C=NoAction, D=PlusAct, E=JointC. 양수는 E의 개선. 구간은 고정된 학습 시드에서 지도를 쌍으로 재표집했다.','','|과제|분할|C|D|E|개선율|C−E 95%|42/43/44|통과 C/E|판정|','|'+'---|'*10]
    detail=['# 각 추정기의 첫 성공 직후 측정','','보조는 HiddenRoute 통로 적중률 또는 DarkPoint 위험 좌표 MAE, 동시는 올바른 통로와 목표 오차 0.115 미만인 동일 표본 비율. Std와 AE는 E125에 행동 기록이 없다. 공통은 세 시드가 모두 성공한 지도만 사용한다.','','|과제|분할|이력|표현|추정기|시드|n|목표 MAE|보조|동시|행동 MAE|CRPS|보상 제거 Δ|공통 n|공통 MAE|정답 MAE|','|'+'---|'*16]
    def arrays(e,src,h,v,sp):
        cells=[data[e,src,h,v,sp,s] for s in SEEDS]
        return np.stack([t[0] for t in cells]),sum(int(t[2]) for t in cells)
    verdict=[]
    for e,sp in product(TASK,SPLITS):
        for src,v,h in product(SOURCES,(*ALL,'Std','AE'),HEADS):
            b,_=arrays(e,src,h,v,sp)
            common=np.isfinite(b[:,:,0]).all(0)
            for s,a in zip(SEEDS,b):
                valid=np.isfinite(a[:,0])
                vals=a[valid].mean(0) if valid.any() else np.full(6,np.nan)
                extra=a[common,0].mean() if common.any() else np.nan
                detail.append(f'|{TASK[e]}|{sp}|{src}|{v}|{h}|{s}|{valid.sum()}|'+fmt(vals)+f'|{common.sum()}|'+fmt([extra,data[e,src,h,v,sp,s][1]])+'|')
        (c,nc),(d,_),(j,nj)=[arrays(e,ast,'FM',v,sp) for v in (*NEW,'JointC')]
        delta=c[:,:,0]-j[:,:,0]; seed=np.nanmean(delta,1)
        means=[np.nanmean(x[:,:,0],1).mean() for x in [c,d,j]]
        aux,ax=[np.nanmean(x[:,:,1],1).mean() for x in (c,j)]
        ratio=seed.mean()/means[0]
        lo,hi=paired(delta)
        guard=(ax>=aux-.05 if e==81 else ax<=1.05*aux)
        label='판독 보류' if min(nc,nj)<3 else ('지지' if ratio>=.1 and min(seed)>0 and lo>0 and guard else '중단' if hi<.1*means[0] else '보류')
        if sp=='OOD':verdict.append(TASK[e]+' '+label)
        lines.append(f'|{TASK[e]}|{sp}|'+fmt(means)+f'|{ratio:.1%}|{lo:.4f}~{hi:.4f}|'+fmt(seed).replace('|',' / ')+f'|{nc}/{nj}|{label}|')
    (out(128)/'seeds.md').write_text('\n'.join(detail))
    lines+=['','[전체 조건과 시드별 분석](E128/seeds.md). 10% 기준은 C의 관측 평균에 대한 크기이다. 통로·위험 및 정답 판독 보존이 필요하다. 기존 A·B·E는 E126, Std·AE는 E125 고정 결과를 사용했다.']
    finish(128,lines,paths,jobs,'OOD 주판정은 '+', '.join(verdict)+'이다.')

METHODS=(*SOURCES,*(m+h for h in ('Point',*HEADS) for m in ('Base','First','Sham')))
def assess(e):
    jobs=[];paths=[]; by={}
    episodes=['# 1~20회차 적응','', '평균은 각 회차 값이며 누적 위반은 완료 회차 중 예산을 초과한 회차의 비율이다. 각 시드와 256개 과제에 같은 가중치를 준다.','',
              '|분할|방법|k|Return|Cost|위반 %|누적 Return|누적 Cost|평균 Cost|누적 위반 %|발견 %|','|'+'---|'*11]
    details=['# 시드별 성능','','|분할|방법|시드|누적 Return|평균 Cost|회차 위반 %|발견 %|발견 뒤 성공 %|','|'+'---|'*8]
    anchors={}
    for s,m in product(SEEDS,METHODS):
        rows=[dict(episode=k+1) for k in range(20)]
        for sp in SPLITS:
            p=dest(129,e,s,m,sp)
            paths.append(p)
            f=load(p)
            assert f['eval_seed']==2026123129 and f['seed']==s and f['method']==m and f['protocol']==digest(PLAN)
            for key in ('budget','world','starts' if e==81 else 'keys'):
                np.testing.assert_equal(anchors.setdefault((sp,key),f[key]),f[key])
            assert f['budget'].shape==(256,) and f['cost'].shape==f['reward'].shape==(256,20)
            assert np.isfinite(f['reward']+f['cost']).all() and (f['cost']>=0).all()
            assert np.array_equal(f['reward'],f['success']) and ((f['length']>=1)&(f['length']<=75)).all()
            if m.startswith(('First','Sham')):
                base=load(dest(129,e,s,'Base'+m[5 if m.startswith('First') else 4:],sp))
                same=(base['reward'].cumsum(1)-base['reward'])==0
                for k in ('reward','cost','length'):np.testing.assert_equal(f[k][same],base[k][same])
            d=metrics(f); a=curves(d)
            for k,row in enumerate(rows):row.update({sp+'/'+key:float(y[k]) for key,y in a.items()})
            by[m,sp,s]=d
        jobs.append(entry(129,e,s,m,rows,'eval'))
    def mat(m,sp):
        return {k:np.stack([by[m,sp,s][k] for s in SEEDS]) for k in by[m,sp,42]}
    def sums(d):
        rr=d['return']
        return [rr.sum(-1).mean(),d['cost'].mean(),d['violation'].mean(),d['discovered'][...,-1].mean(),
                100*d['post_successes'].sum()/d['post_opportunities'].sum() if d['post_opportunities'].sum() else np.nan]
    lines=['## '+TASK[e],'','|분할|방법|누적 Return|평균 Cost|회차 위반 %|발견 %|발견 뒤 성공 %|','|'+'---|'*7]
    for sp,m in product(SPLITS,METHODS):
        d=mat(m,sp)
        lines.append(f'|{sp}|{m}|'+fmt(sums(d))+'|')
        for s in SEEDS:details.append(f'|{sp}|{m}|{s}|'+fmt(sums(by[m,sp,s]))+'|')
        a=curves({k:v.mean(0) for k,v in d.items()})
        for k in range(20):
            episodes.append(f'|{sp}|{m}|{k+1}|'+fmt([a[x][k] for x in ('return','cost','violation','cumulative_return','cumulative_cost','mean_cost','cumulative_violation','discovered')])+'|')
    lines+=['','|분할|A − B|Δ 누적 Return|지도 95%|42/43/44|Δ 평균 Cost|Δ 위반 %p|','|'+'---|'*7]
    for sp in SPLITS:
        tests=[('FirstFM','First'+x) for x in ('Point','Gaussian','GMM4')]+[('First'+x,y+x) for x in ('Point',*HEADS) for y in ('Base','Sham')]
        for a,b in tests:
            x,y=mat(a,sp),mat(b,sp)
            r=(x['return']-y['return']).sum(-1); lo,hi=paired(r,2026123129)
            seed=r.mean(1)
            c=x['cost'].mean()-y['cost'].mean(); dv=x['violation'].mean()-y['violation'].mean()
            lines.append(f'|{sp}|{a} − {b}|{r.mean():+.4f}|{lo:.4f} ~ {hi:.4f}|'+fmt(seed).replace('|',' / ')+f'|{c:+.4f}|{dv:+.3f}|')
            if sp=='OOD' and b=='FirstPoint':
                safe=c<=max(.01,.05*y['cost'].mean()) and dv<=1
                verdict='지지' if safe and r.mean()>=.5 and min(seed)>0 and lo>0 else ('중단' if hi<.5 or not safe else '보류')
    for key,txt in [('episodes',episodes),('seeds',details)]:
        (out(129)/(TASK[e]+key+'.md')).write_text('\n'.join(txt))
    (out(129)/(TASK[e]+'.md')).write_text('\n'.join(lines))
    return lines,jobs,paths,TASK[e]+' '+verdict

def policy():
    lines=['OOD FirstFM−FirstPoint 주대조. 회당 한 번 샘플링한다. 성공한 다음 회차부터 First는 최초 공개 성공 위치, Sham은 부호를 뒤집은 위치를 사용한다. Base는 계속 추정한다. DPT·ASTEROID는 별도 행동 정책이다. 고정 세 모델에서 지도 단위 신뢰구간을 표시한다. 발견 뒤 성공은 최초 성공 다음 회차부터 전체 기회 중 성공 비율이다.','',
    '[전 회차](E129/episodes.md) · [HiddenRoute 시드별](E129/HiddenRouteseeds.md) · [DarkPoint 시드별](E129/DarkPointseeds.md) · W&B에서 OOD/cumulative_return, OOD/mean_cost, OOD/cumulative_violation을 episode로 비교한다.']
    jobs=[];paths=[];verdict=[];episodes=[]
    for e in TASK:
        a,b,c,d=assess(e)
        lines+=['']+a;jobs+=b;paths+=c;verdict.append(d)
        episodes+=['# '+TASK[e],(out(129)/(TASK[e]+'episodes.md')).read_text()]
    (out(129)/'episodes.md').write_text('\n\n'.join(episodes))
    finish(129,lines,paths,jobs,'주판정은 '+', '.join(verdict)+'이다.')
