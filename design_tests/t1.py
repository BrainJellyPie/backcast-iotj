from core import *
S=np.load('../lcl_seen.npy');rng=np.random.default_rng(0);S=S[rng.permutation(len(S))];D=28
f=train_local('dlinear',S[:700]);T=168+27*24
def cut(d,n): return torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(d[:n])]))
xv=cut(S[1400:1500],60);y=release(f,xv,D)
t=time.time();yy,J=jac(f,xv[:,:168].repeat(5,1));print('jac',len(J),time.time()-t)
sc=y.mean((1,2,3))[:,None].clamp(min=.02)
# structural prior: weekly mean forecast profile in log space, stationary covariance
prof=y[:,:,0].mean(1).repeat(1,T//24)
for cc in (.02,.05,.15):
  for sdv in (.5,.8):
    c=cc*sc;m=torch.log(prof.clamp(min=.01)+c);t=time.time()
    x,u,v=smooth(f,y,m,torch.full_like(m,1/sdv**2),c,.01/12**.5,iters=8,jac_at=(0,2,4))
    e,co,k=scores(x,xv);print(cc,sdv,'NMAE %.4f corr %.3f peak %.3f'%(e.mean(),co.mean(),k.mean()),'%.1fs'%(time.time()-t))
