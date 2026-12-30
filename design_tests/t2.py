from core import *
S=np.load('../lcl_seen.npy');rng=np.random.default_rng(0);S=S[rng.permutation(len(S))];D=28;T=168+27*24
f=train_local('dlinear',S[:700])
def cut(d,n): return torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(d[:n])]))
xv=cut(S[1400:1500],100);y=release(f,xv,D);sh=S[700:1400];r=np.random.default_rng(1);n=600;i=r.integers(0,700,n);d=r.integers(0,(8736-T)//24,n)*24;xs=torch.tensor(np.stack([sh[a,b:b+T] for a,b in zip(i,d)]));ys=release(f,xs,D)
def prior0(y): sc=y.mean((1,2,3))[:,None].clamp(min=.02);c=.05*sc;return torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c),c
q=.01/12**.5
def run(y,m,P,c): 
    o=[]
    for a in range(0,len(y),50): o.append(smooth(f,y[a:a+50],m[a:a+50],P[a:a+50],c[a:a+50],q,iters=5,jac_at=(0,2)))
    return [torch.cat(z) for z in zip(*o)]
ms,cs=prior0(ys);mv,cv=prior0(y);t=time.time()
A=run(ys,ms,torch.full_like(ms,4.),cs);V=run(y,mv,torch.full_like(mv,4.),cv);print('solve',time.time()-t);print('val',nmae(V[0],xv).mean(),'shadow',nmae(A[0],xs).mean())
torch.save((xs,ys,A,xv,y,V,cs,cv,ms,mv),'t2.pt')
e=(V[0]-xv).abs()/xv.mean(1,keepdim=True);print('error by day',e.reshape(100,-1,24).mean((0,2)).numpy().round(3));print('by hour',e.reshape(100,-1,24).mean((0,1)).numpy().round(3))
# residual autocorrelation of u errors
R=(torch.log(xs+cs)-ms).reshape(n,-1);R=(R-R.mean(1,keepdim=True));ac=[(R[:,:T-l]*R[:,l:]).mean().item()/(R*R).mean().item() for l in list(range(0,8))+[23,24,25,48,72,96,120,144,168]];print('prior residual acf',np.round(ac,3),'sd',R.std().item())
