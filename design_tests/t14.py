# is the posterior of a foundation-model release wide? randomise-then-optimise samples and their median
from attack import *
f=Public('bolt');xv,y,u,v,m,b,c,mr,br=torch.load('t13_bolt.pt');n=8;xv,y,u,v,m,b,c,mr,br=[z[:n] for z in (xv,y,u,v,m,b,c,mr,br)];T=816
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];xs=torch.tensor(S[700:900,:T]);ys=release(f,xs,28)
cs=.05*level(ys);ms=torch.log(ys[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+cs);r=(torch.log(xs+cs)-ms).reshape(200,-1,24);mb=r.mean((0,1));sd=(r-mb).std((0,1));C,k0=corr_prior(((r-mb)/sd).flatten(1));Ci=torch.linalg.inv(C);Lc=torch.linalg.cholesky(C)
E=lambda x:nmae(x.clamp(min=0),xv).mean();X0=(torch.exp(u)-c);print('MAP',E(X0));torch.manual_seed(0);slow=(100.,50.,25.,12.,6.,3.,2.,1.5,1.);U=[u];t=time.time()
for k in range(4):
    mp=m+(torch.randn(n,T)@Lc.T)*b*k0*.7;_,uk,_=solve(f,y+torch.randn_like(y)*QS(.01),mp,b,Ci,c,.01,k0,it=12,anneal=slow,bs=8);U.append(uk);Z=torch.stack(U[1:]);print(k,'single %.4f'%E(torch.exp(uk)-c),'median of samples %.4f'%E(torch.exp(Z.median(0)[0])-c),'mean u %.4f'%E(torch.exp(Z.mean(0))-c),'with MAP %.4f'%E(torch.exp(torch.stack(U).mean(0))-c),'%.0fs'%(time.time()-t),flush=True)
