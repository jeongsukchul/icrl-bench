from residual_report import *
def build():
    lines=['# Success groups and location-memory contrast','', 'Number of maps where 42·43·44 all succeeded, and the success group per seed. Actual and swapped are the goal MAE of the first success location and of the first success location of another successful map, and the difference is actual−swapped. Resampled 3,000 times with equal map weights. The difference seen on shared maps is a secondary statistic and cannot be generalized to undiscovered tasks. The corridor is, in order, the mean over three readers and three models on the Coord, Var, JointC ground-truth codes.','','|Task|Split|History|n each|Shared n|Actual|Swapped|Difference 95%|Shared Δ|Ground-truth corridor|','|'+'---|'*10]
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
