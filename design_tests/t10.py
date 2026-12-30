from attack import *
name=sys.argv[1];n=int(sys.argv[2]);S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];f=Public(name);D=28;T=nhours(f,D);R=816
sh=torch.tensor(S[700:1400,:T]);xv=torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(S[1400:1400+n])]));t=time.time();y=release(f,xv,D)
ys=release(f,sh[:200],D);xs=sh[:200]
def prep(y): c=.05*level(y);return torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c),c
ms,cs=prep(ys);r=(torch.log(xs+cs)-ms).reshape(200,-1,24);mb=r.mean((0,1));sd=(r-mb).std((0,1));C,k0=corr_prior(((r-mb)/sd).flatten(1));Ci=torch.linalg.inv(C);print('prior sd',sd.mean().item(),k0,'t',time.time()-t,flush=True)
m,c=prep(y);m=m+mb.repeat(T//24);b=sd.repeat(T//24).expand(n,T);E=lambda x:nmae(x[:,-R:],xv[:,-R:]).mean()
yv=y[:,:,0];print('next-day read %.4f'%E(torch.cat([yv[:,:1].expand(-1,6,-1).reshape(n,-1),yv.reshape(n,-1)],1)),'prior mean %.4f'%E(torch.exp(m)-c))
for it,an in ((10,(30.,10.,3.,1.)),(16,(100.,50.,25.,12.,6.,3.,2.,1.5,1.)),(16,(100.,50.,25.,12.,6.,3.))):
    t=time.time();o=[smooth(f,y[a:a+8],m[a:a+8],prec(b[a:a+8],Ci),c[a:a+8],QS(.01),iters=it,jac_at=range(it),anneal=an) for a in range(0,n,8)];xh,u,v=[torch.cat(z) for z in zip(*o)]
    res=(release(f,xh.clamp(min=0),D,0)-y).pow(2).mean((1,2,3)).sqrt();print(name,it,an,'NMAE %.4f'%E(xh),'corr %.3f peak %.3f'%tuple(np.mean(a) for a in scores(xh[:,-R:],xv[:,-R:])[1:]),'z %.2f'%((torch.log(xv+c)-u)/v.sqrt())[:,-R:].std().item(),'rms',np.quantile(res.numpy(),[.1,.5,.9]).round(4),'pred sd',v[:,-R:].sqrt().mean().item(),'%.0fs'%(time.time()-t),flush=True)
