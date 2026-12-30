"""share of the history that stays unresolved, measured exactly as in proposition 2: mean posterior variance in prior-whitened coordinates"""
from defend import *
op,sh,va,vi=split('lcl',0);q=.01;OUT={}
def share(f,D,k,guard=None):
    T=nhours(f,D);x=fixed(vi,k,T);y=release(f,x,D,q);xs=draw(sh,300,T,10);ys=release(f,xs,D,q);pr=Prior(ys,xs);m,b,c=pr(y,T);w,st=windows(x,f,D);_,J=jac(f,w.reshape(-1,f.L));J=J.reshape(k,D,24,f.L);R=24*(D+math.ceil(f.L/24)-1);v=[];W=None
    if guard: lv=level(y);_,W=guard.view(guard.release(y[:,:,0]/lv[:,:,None],None),D,1.)
    for i in range(k):
        A=torch.zeros(D*24,T)
        for d,a in enumerate(st): A[d*24:d*24+24,a:a+f.L]=J[i,d]
        A=A if W is None else W@A
        s=torch.linalg.svdvals((A*(x[i]+c[i])/QS(q)@(pr.L*(b[i]*pr.k)[:,None])).double());v.append(1-float((s**2/(1+s**2)).sum())/R)
    return np.array(v)
for name in ('dlinear','mlp','patchtst','ttm','bolt'):
    f=make(name,op,0)
    for D in ((1,2,4,7,14,28,56) if name in LOCAL else (2,7,14,28)): OUT[(name,D)]=share(f,D,{'bolt':3,'ttm':6}.get(name,20));print(name,D,OUT[(name,D)].mean().round(3),'floor %.3f'%(1-D/(D+math.ceil(f.L/24)-1)),flush=True)
f=make('dlinear',op,0);xo=draw(op,700,840,5);L=xo[:,:168].mean(1).clamp(min=.05);S=release(f,xo[:,:816],28,0)[:,:,0]/L[:,None,None];act=torch.stack([xo[:,168+24*d:192+24*d] for d in range(28)],1)/L[:,None,None]
for r,w in ((16,2),(16,4),(24,7),(16,7),(8,7),(4,7),(16,14),(24,14),(16,28)): N=r*math.ceil(28/w);OUT[('guard',r,w)]=share(f,28,20,FewNumbers(r,w).fit(S,act));print('guard',r,w,N,OUT[('guard',r,w)].mean().round(3),'floor %.3f'%(1-N/816),flush=True)
pickle.dump(OUT,open('res/law.pkl','wb'))
