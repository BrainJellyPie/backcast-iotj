"""numerical check of propositions 1 and 2 on real forecasters and homes"""
from defend import *
op,sh,va,vi=split('lcl',0);out=[]
for name in ('dlinear','mlp','patchtst'):
    f=make(name,op,0)
    for D in (2,7,14,28):
        T=nhours(f,D);x=fixed(va,2,T).double();f=f.double();w,st=windows(x,f,D);_,J=jac(f,w.reshape(-1,168).double()) if False else (None,None)
        z=w.reshape(-1,168).requires_grad_(True);y=f(z).flatten(1);J=torch.stack([torch.autograd.grad(y[:,k].sum(),z,retain_graph=True)[0] for k in range(24)],1).reshape(2,D,24,168)
        for i in range(2):
            A=torch.zeros(24*D,T,dtype=torch.double)
            for d,a in enumerate(st): A[24*d:24*d+24,a:a+168]=J[i,d]
            s=torch.linalg.svdvals(A);last=[torch.linalg.svdvals(J[i,d][:,-24:]) for d in range(D)];out.append((name,D,int((s>s[0]*1e-10).sum()),24*D,T-int((s>s[0]*1e-10).sum()),float(min(q[-1]/q[0] for q in last))))
        f=f.float()
for o in out: print('%-9s D=%2d rank %4d (24D = %4d)  free directions %4d  smallest relative singular value of a last-day block %.1e'%o)
assert all(o[2]==o[3] and o[4]==144 for o in out);print('proposition 1 holds in all',len(out),'cases')
D=28;T=816;f=make('dlinear',op,0);xs=draw(sh,400,T,1);ys=release(f,xs,D,.01);pr=Prior(ys,xs);x=fixed(va,2,T);y=release(f,x,D,.01);m,b,c=pr(y,T);w,st=windows(x,f,D);_,J=jac(f,w.reshape(-1,168));J=J.reshape(2,D,24,168);S=ys[:,:,0]/level(ys)[:,:,None];act=S.clone()
for r,wk in ((16,2),(16,7),(4,7)):
    M=FewNumbers(r,wk).fit(S,S);z=M.release(y[:,:,0]/level(y)[:,:,None],None);obs,W=M.view(z,D,1e-6);A=torch.zeros(24*D,T)
    for d,a in enumerate(st): A[24*d:24*d+24,a:a+168]=J[0,d]
    H=(W@A)*(x[0]+c[0])/level(y)[0];L=pr.L*(b[0]*pr.k)[:,None];s=torch.linalg.svdvals((H@L).double());N=r*math.ceil(D/wk);white=float((1/(1+s**2)).sum()+T-len(s))/T;print(f'guard r={r} w={wk}: numbers {N}, rank {int((s>s[0]*1e-9).sum())}, mean whitened posterior variance {white:.4f} >= {1-N/T:.4f}');assert white>=1-N/T-1e-9
