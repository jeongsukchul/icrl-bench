"""Episode-initial calibration. Samples used to tune, audit and act are disjoint."""
import jax
import jax.numpy as j
from handoff import T, samples, decode

P = 256
CHUNK = 8
FIELDS = ('scale','pilot','target','bracket','g_x','g_y','f_x','f_y',
          'g_meanvar','f_meanvar','g_sat','f_sat','g_norm','f_norm',
          'g_clip','f_clip','g_mx','g_my','f_mx','f_my')

def variance(a):
    return j.var(a, axis=1, ddof=1)

def solve(fn, target):
    """Use the first bracket, without assuming a monotonic response to scaling."""
    grid = j.exp2(j.arange(-5, 7, dtype=j.float32))
    values = jax.lax.map(lambda s: fn(j.full_like(target,s)), grid)
    dif = values-target[None]
    best = j.argmin(abs(dif), axis=0)
    err = dif[best,j.arange(target.size)]
    cross = dif[:-1]*dif[1:] <= 0.
    idx = j.argmax(cross,axis=0)
    ok = cross.any(0)
    def step(_,state):
        l,r,el,s,delta = state
        mid = j.sqrt(l*r)
        d = fn(mid)-target
        left = el*d <= 0.
        update = ok & (abs(d)<abs(delta))
        return (j.where(left,l,mid),j.where(left,mid,r),j.where(left,el,d),
                j.where(update,mid,s),j.where(update,d,delta))
    result = jax.lax.fori_loop(0,7,step,(grid[idx],grid[idx+1],dif[idx,j.arange(target.size)],grid[best],err))
    return result[3], target+result[4], ok

def compare(ctrl,cfg,stats,heads,cg,cf,public,keys,head_mode):
    def generate(k):
        # Independent per world/episode, shared across the two estimators and all scales.
        u = jax.vmap(lambda a: jax.random.normal(a,(P,34)))(k)
        g,f = [samples({'head':head},kind,h,u[:,:,:32],16)
               for head,kind,h in zip(heads,('gaussian','fm'),(cg,cf))]
        return g,f,u[:,:,32:]
    m = samples({'head':heads[0]},'gaussian',cg,j.zeros((len(cg),1,32)),16)
    mc = decode(m,stats)[0]
    center = T.action_from_code(ctrl,public,mc[:,0],cfg)[0][:,None]
    repeated = j.broadcast_to(public[:,None],(len(public),P,public.shape[-1]))
    def actor(code):
        mu,ls = T.action_from_code(ctrl,repeated.reshape(-1,public.shape[-1]),code.reshape(-1,32),cfg)
        return mu.reshape(-1,P,2),j.exp(j.broadcast_to(ls,mu.shape).reshape(-1,P,2))
    def adjust(g,s):
        k = s[:,None,None]
        code,clip = decode(j.where(head_mode,g,m+k*(g-m)),stats)
        mu,sigma = actor(code)
        return j.where(head_mode,center+k*(mu-center),mu),sigma,code,clip
    g,f,eps = generate(keys[:,0])
    mu,sigma = actor(decode(f,stats)[0])
    target = variance(j.tanh(mu+sigma*eps)).sum(-1)
    def objective(s):
        mv,sd,_,_ = adjust(g,s)
        return variance(j.tanh(mv+sd*eps)).sum(-1)
    scale,pred,ok = solve(objective,target)
    g,f,eps = generate(keys[:,1])
    gm,gs,gz,gclip = adjust(g,scale)
    fz,fclip = decode(f,stats)
    fm,fs = actor(fz)
    ga,fa = j.tanh(gm+gs*eps),j.tanh(fm+fs*eps)
    gv,fv = variance(ga),variance(fa)
    norm = lambda x:j.linalg.norm(x,axis=-1).mean(1)
    sat = lambda a:(abs(a)>.95).mean((1,2))
    return j.stack([scale,pred,target,ok,gv[:,0],gv[:,1],fv[:,0],fv[:,1],
                    variance(j.tanh(gm)).sum(-1),variance(j.tanh(fm)).sum(-1),
                    sat(ga),sat(fa),norm(gz),norm(fz),gclip.mean(1),fclip.mean(1),
                    *ga.mean(1).T,*fa.mean(1).T],axis=-1)

def calibrate(ctrl,cfg,stats,heads,conditions,public,keys,head_mode,active):
    # Pack asynchronous starts. All active rows are processed, including partial chunks.
    n = len(active)
    rows = j.nonzero(active,size=n,fill_value=n)[0].reshape((-1,CHUNK))
    def batch(i,acc):
        ids = rows[i]
        cg,cf = [c[ids] for c in conditions]
        result = compare(ctrl,cfg,stats,heads,cg,cf,public[ids],keys[ids],head_mode)
        return acc.at[ids].set(result,mode='drop')
    return jax.lax.fori_loop(0,(active.sum()+CHUNK-1)//CHUNK,batch,j.zeros((n,len(FIELDS))))
