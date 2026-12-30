from core import *
D=28;T=168+27*24;q=.01/12**.5;kind=sys.argv[1]
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];f=train_local(kind,S[:700]);Pc,mb,sdh=torch.load('prior_c.pt')
r=np.random.default_rng(1);sh=S[700:1400];n=700;i=r.integers(0,700,n);d=r.integers(0,(8736-T)//24,n)*24;xs=torch.tensor(np.stack([sh[a,b:b+T] for a,b in zip(i,d)]));xv=torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(S[1400:1500])]))
def prep(y): sc=y.mean((1,2,3))[:,None].clamp(min=.02);c=.05*sc;return torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c)+mb.repeat(T//24),c,sc
def run(y,m,P,c,it=10):
    o=[smooth(f,y[a:a+50],m[a:a+50],P if P.ndim==3 and len(P)==1 else P[a:a+50],c[a:a+50],q,iters=it,jac_at=range(it),anneal=(30.,10.,3.,1.)) for a in range(0,len(y),50)];return [torch.cat(z) for z in zip(*o)]
out={}
for nm,x in (('s',xs),('v',xv)):
    t=time.time();y=release(f,x,D);m,c,sc=prep(y);a,u,v=run(y,m,Pc[None].expand(50,T,T)[:50] if False else Pc.expand(len(y),T,T),c);print(nm,'solve %.0fs'%(time.time()-t),'NMAE %.4f'%nmae(a,x).mean(),flush=True);out[nm]=(x,y,m,c,sc,a,u,v)
torch.save(out,f't6_{kind}.pt')
