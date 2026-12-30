from core import *
D=28;T=168+27*24;q=.01/12**.5
xs,ys,A,xv,y,V,cs,cv,ms,mv=torch.load('t2.pt',weights_only=False);Pc,mb,sdh=torch.load('prior_c.pt')
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))]
def run(f,y,m,P,cv,**k): o=[smooth(f,y[a:a+50],m[a:a+50],P[a:a+50],cv[a:a+50],q,**k) for a in range(0,len(y),50)];return [torch.cat(z) for z in zip(*o)]
for kind in ('dlinear','mlp','patchtst'):
    f=train_local(kind,S[:700]);n=100 if kind!='patchtst' else 50;xx=xv[:n];y=release(f,xx,D);sc=y.mean((1,2,3))[:,None].clamp(min=.02);c=.05*sc;m=torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c)+mb.repeat(T//24);P=Pc.expand(n,T,T)
    for it,ja,an in ((8,(0,3),(30.,10.,3.,1.)),(12,(0,3,7),(30.,10.,3.,1.)),(12,(0,3,7),(100.,30.,10.,3.,1.)),(16,(0,4,8,12),(100.,50.,25.,12.,6.,3.,1.5,1.)),(12,tuple(range(12)),(30.,10.,3.,1.))):
        t=time.time();x,u,v=run(f,y,m,P,c,iters=it,jac_at=ja,anneal=an);print(kind,it,ja,an,'NMAE %.4f'%nmae(x,xx).mean(),'z-sd %.2f'%((torch.log(xx+c)-u)/v.sqrt()).std().item(),'%.0fs'%(time.time()-t),flush=True)
