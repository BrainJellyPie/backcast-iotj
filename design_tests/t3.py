from core import *
D=28;T=168+27*24;q=.01/12**.5
xs,ys,A,xv,y,V,cs,cv,ms,mv=torch.load('t2.pt',weights_only=False)
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];f=train_local('dlinear',S[:700])
# empirical covariance of the prior residual, stationary (Toeplitz) + weekly profile sd by hour of day
R=(torch.log(xs+cs)-ms);mb=R.reshape(len(R),-1,24).mean((0,1));Rz=R-mb.repeat(T//24);h=Rz.reshape(len(R),-1,24);sdh=h.std((0,1));Rz=(h/sdh).reshape(len(R),-1)
ac=np.array([(Rz[:,:T-l]*Rz[:,l:]).sum().item()/(T-l)/len(Rz) for l in range(T)]);ac/=ac[0];ac*=np.exp(-np.arange(T)/400)
from scipy.linalg import toeplitz
C=toeplitz(ac);w,U=np.linalg.eigh(C);w=np.clip(w,.02,None);C=torch.tensor((U*w)@U.T,dtype=torch.float32);sd=sdh.repeat(T//24);Pc=torch.linalg.inv(C*sd[:,None]*sd[None]);Pc=(Pc+Pc.T)/2;torch.save((Pc,mb,sdh),'prior_c.pt')
def run(m,P,**k): o=[smooth(f,y[a:a+50],m[a:a+50],P[a:a+50],cv[a:a+50],q,**k) for a in range(0,100,50)];return [torch.cat(z) for z in zip(*o)]
for nm,m,P in (('white',mv,torch.full_like(mv,4.)),('colored',mv+mb.repeat(T//24),Pc.expand(100,T,T))):
    for it,ja,an in ((5,(0,2),(30.,5.,1.)),(8,(0,2,4),(30.,5.,1.)),(12,(0,2,4,7),(30.,5.,1.)),(12,(0,1,2,3,4,5,6,7,8,9,10,11),(30.,5.,1.)),(12,(0,2,4,7),(1.,)),(14,(0,2,4,6,9),(100.,30.,10.,3.,1.))):
        t=time.time();x,u,v=run(m,P,iters=it,jac_at=ja,anneal=an);print(nm,it,ja,an,'NMAE %.4f'%nmae(x,xv).mean(),'med %.4f'%np.median(nmae(x,xv)),'z-sd',((torch.log(xv+cv)-u)/v.sqrt()).std().item(),'%.0fs'%(time.time()-t),flush=True)
