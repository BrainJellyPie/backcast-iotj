# refiner: more shadow data, pooled over forecasters, transfer to a forecaster it never saw
from attack import *
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];D=28;T=816
def prep(y,mb,sd): c=.05*level(y);return torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c)+mb.repeat(T//24),sd.repeat(T//24).expand(len(y),T),c
r=np.random.default_rng(3);sh=S[700:1400]
def draw(n): i=r.integers(0,len(sh),n);d=r.integers(0,(8736-T)//24,n)*24;return torch.tensor(np.stack([sh[a,b:b+T] for a,b in zip(i,d)]))
xv=torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(S[1400:1460])]));sets={};val={};t=time.time()
for kind,n in (('dlinear',1200),('mlp',500),('patchtst',300)):
    f=train_local(kind,S[:700]);xs=draw(n);y=release(f,xs,D);c=.05*level(y);q=torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c);R=(torch.log(xs+c)-q).reshape(n,-1,24);mb=R.mean((0,1));sd=(R-mb).std((0,1));C,k0=corr_prior(((R-mb)/sd).flatten(1));Ci=torch.linalg.inv(C)
    m,b,c=prep(y,mb,sd);_,u,v=solve(f,y,m,b,Ci,c,.01,k0,it=12,anneal=(100.,30.,10.,3.,1.));sets[kind]=(xs,y,u,v,m,b,c)
    yv=release(f,xv,D);m,b,c=prep(yv,mb,sd);a,u,v=solve(f,yv,m,b,Ci,c,.01,k0,it=12,anneal=(100.,30.,10.,3.,1.));val[kind]=(xv,yv,u,v,m,b,c);print(kind,'%.4f'%nmae(a,xv).mean(),'k0',k0,'%.0fs'%(time.time()-t),flush=True)
torch.save((sets,val),'t11.pt')
