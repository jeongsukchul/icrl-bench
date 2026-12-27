from residual_report import *
def build():
    lines=['# 성공 집단과 위치 기억 대조','', '42·43·44 모두 성공한 지도 수와 시드별 성공 집단. 실제와 교환은 첫 성공 위치와 다른 성공 지도의 첫 성공 위치가 갖는 목표 MAE이며 차이는 실제−교환이다. 같은 지도 가중치로 3,000번 재표집했다. 공통 지도에서 본 차이는 보조 통계이고 미발견 과제에 일반화할 수 없다. 통로는 순서대로 Coord, Var, JointC 정답 코드에서 세 판독기와 세 모델 평균이다.','','|과제|분할|이력|각 n|공통 n|실제|교환|차이 95%|공통 Δ|정답 통로|','|'+'---|'*10]
    for e,sp,src in product(TASK,SPLITS,SOURCES):
        tab=np.full((3,256,2),np.nan);gates=[]
        for k,s in enumerate(SEEDS):
            if e==81:
                a=load(out(127)/f'{s}_{sp}_{src}.npz')
                xy=a['xy'][:,1:]
            else:
                a=load(out(124)/f'{s}_{sp}_{src}.npz')
                xy=a['seq'][np.arange(len(a['index'])),a['lengths'][:,0],-5:-3]
            ix=a['index']
            for v in PROBES:
                with np.load(dest(126,e,s,v+'Gaussian',sp)) as f:
                    assert f['eval_seed']==ES and f[src+'_prefix_hash']==a['prefix_hash']
                    np.testing.assert_equal(f[src+'_index'],ix)
                    c=f[src+'_context']
                    if k==0:ref=c
                    np.testing.assert_equal(c,ref)
                    if e==81:
                        rr=[f['reconstructed']]+[load(dest(127,e,s,v+'R'+str(r),sp))['pred'] for r in (1,2)]
                        gates.append(np.mean(np.stack(rr)[:,:,:3].argmax(-1)==c[:,:3].argmax(1)))
            if len(ix):
                tab[k,ix]=np.stack([np.abs(x-a['goal']).mean(-1) for x in (xy,np.roll(xy,1,axis=0))],-1)
        n=np.isfinite(tab[:,:,0]).sum(1)
        cm=np.isfinite(tab[:,:,0]).all(0)
        dd=tab[:,:,0]-tab[:,:,1]
        q=paired(dd[n>0])
        z=np.nanmean(tab[n>0],1).mean(0)
        lines.append(f'|{TASK[e]}|{sp}|{src}|'+ '/'.join(map(str,n))+f'|{cm.sum()}|'+fmt(z)+f'|{q[0]:.3f} ~ {q[1]:.3f}|'+fmt([dd[:,cm].mean() if cm.any() else np.nan])+'|'+(fmt(np.array(gates).reshape(3,3).mean(0)).replace('|',' / ') if gates else '—')+'|')
    (out(127)/'overlap.md').write_text('\n'.join(lines))
    print('\n'.join(lines[-8:]))
if __name__=='__main__':build()
