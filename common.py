"""Splits, population prior, shared refiner and the full BackCast attack."""
from baselines import *
LOCAL=('dlinear','mlp','patchtst');SLOW=(100.,50.,25.,12.,6.,3.,2.,1.5,1.);FAST=(30.,10.,3.,1.)
def split(ds,seed):
    """operator homes / shadow homes / validation homes / victims.  London victims come from homes never opened during design."""
    if ds=='lcl':
        a=np.load('../lcl_seen.npy');b=np.load('../lcl_new.npy');p=np.random.default_rng(seed).permutation(len(a));v=np.random.default_rng(77).permutation(len(b));a=a[p];return a[:700],a[700:1900],a[1900:1960],b[v[seed*120:seed*120+120]]
    a=np.load(f'../{ds}.npy');a=a[np.random.default_rng(100).permutation(len(a))];o,s,l=(250,400,40) if ds=='heapo' else (700,1200,60);n=o+s+l;pool,rest=a[:n],a[n:]          # victims never enter the pool of any seed
    if seed: pool=pool[np.random.default_rng(seed).permutation(n)]
    k=min(120,len(rest)//3);return pool[:o],pool[o:o+s],pool[o+s:],rest[seed*k:seed*k+k]
def make(name,op,seed=0,qs=(.5,),L=168): return train_local(name,op,sd=seed,L=L) if name in LOCAL else Public(name,qs,L)
def draw(sh,n,T,seed): r=np.random.default_rng(seed);i=r.integers(0,len(sh),n);d=r.integers(0,(sh.shape[1]-T)//24+1,n)*24;return torch.tensor(np.stack([sh[a,b:b+T] for a,b in zip(i,d)]))
def fixed(v,n,T): m=(v.shape[1]-T)//24;return torch.tensor(np.stack([v[k][24*((37*k)%(m+1)):][:T] for k in range(n)]))
def base_mean(y,T): c=.05*level(y);return torch.log(y[:,:,y.shape[2]//2].clamp(min=0).mean(1).repeat(1,T//24).clamp(min=.01)+c),c
class Prior:
    """population prior of the log load: weekly release profile + hour-of-day bias and spread + stationary correlation"""
    def __init__(s,y,x):
        T=x.shape[1];m,c=base_mean(y,T);r=(torch.log(x+c)-m).reshape(len(x),-1,24);s.mb=r.mean((0,1));s.sd=(r-s.mb).std((0,1));s.C,s.k=corr_prior(((r-s.mb)/s.sd).flatten(1));s.Ci=torch.linalg.inv(s.C);s.L=torch.linalg.cholesky(s.C)
    def __call__(s,y,T): m,c=base_mean(y,T);return m+s.mb.repeat(T//24),s.sd.repeat(T//24).expand(len(y),T),c
def stage1(f,y,pr,T,q,restarts=0,seed=0,rho=None,mask=None,bs=None,iters=None):
    pub=isinstance(f,Public) or getattr(f,'pub',False);bs=bs or (10 if pub else 50);an=SLOW;it=iters or (14 if pub or getattr(f,'k','')=='patchtst' else 12);an=an if it==14 else (100.,30.,10.,3.,1.)
    m,b,c=pr(y,T);_,u,v=solve(f,y,m,b,pr.Ci,c,q,pr.k,it=it,anneal=an,bs=bs,rho=rho,mask=mask);U,V=[u],[v];g=torch.Generator().manual_seed(seed)
    for k in range(restarts):
        mp=m+(torch.randn(m.shape,generator=g)@pr.L.T)*b*pr.k*.5;yp=y+torch.randn(y.shape,generator=g)*(QS(q) if rho is None else 0)
        _,u,v=solve(f,yp,mp,b,pr.Ci,c,q,pr.k,it=it,anneal=an,bs=bs,rho=rho,mask=mask);U.append(u);V.append(v)
    U=torch.stack(U);return U.mean(0),torch.stack(V).mean(0)+(U.var(0) if restarts else 0),m,b,c
def backcast(f,y,pr,ref,T,q,restarts=0,k=1.,rho=None,mask=None,seed=0,full=False):
    u,v,m,b,c=stage1(f,y,pr,T,q,restarts,seed,rho,mask);x1=torch.exp(u)-c;mr,br=apply_refiner(ref,y,u,v,m,b,c);x2=torch.exp(mr)-c;pub=isinstance(f,Public)
    _,u3,v3=solve(f,y,mr,br,torch.eye(T),c,q,k,it=8 if pub else 6,u0=mr,anneal=(10.,5.,3.,2.,1.) if pub else (3.,1.),bs=10 if pub else 50,rho=rho,mask=mask);x3=torch.exp(u3)-c
    return dict(x1=x1.clamp(min=0),x2=x2.clamp(min=0),x3=x3.clamp(min=0),u1=u,v1=v,mr=mr,br=br,u3=u3,v3=v3,c=c)
def build_refiner(ds,seed,verbose=True,steps=2200):
    """one refiner per data set and seed; trained only on inversions of two cheap local forecasters at several release lengths and rounding steps"""
    seed=seed if ds=='lcl' else 0                                              # outside London one refiner serves all seeds
    p=f'ckpt/ref_{ds}_{seed}.pt'
    if os.path.exists(p): n=Refiner(W=48,dil=(1,2,4,8,24,48,1,3,24,72));n.load_state_dict(torch.load(p));return n.eval()
    op,sh,va,_=split(ds,seed);sets=[];t=time.time();md=sh.shape[1]//24
    for name in ('dlinear','mlp'):
        f=make(name,op,seed)
        for D,q,n in ((28,.01,500),(28,.01,250),(28,.05,120),(28,.15,120),(14,.01,200),(7,.01,150)):
            T=nhours(f,D);x=draw(sh,n,T,1000*seed+D*7+int(q*100)+n);y=release(f,x,D,q);pr=Prior(y,x) if n>=150 else pr28
            if D==28 and q==.01: pr28=pr
            u,v,m,b,c=stage1(f,y,pr,T,q);sets.append((x,y,u,v,m,b,c))
        if verbose: print('  pool',name,'%.0fs'%(time.time()-t),flush=True)
    torch.manual_seed(seed);X=[rfeat(*s[1:]) for s in sets];w_=np.array([len(s[0])*s[1].shape[1] for s in sets],float);w_/=w_.sum();n=Refiner(W=48,dil=(1,2,4,8,24,48,1,3,24,72));opt=torch.optim.AdamW(n.parameters(),3e-3,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps);r=np.random.default_rng(seed);G=13*24
    for it in range(steps):
        k=r.choice(len(sets),p=w_);x,y,u,v,m,b,c=sets[k];i=torch.randint(0,len(x),(20,));a=int(torch.randint(0,(u.shape[1]-G)//24+1,(1,)))*24;w=slice(a,a+G)
        o=n(X[k][i][:,:,w]);sd=v[i][:,w].sqrt();mu=u[i][:,w]+sd*o[:,0];lb=o[:,1]+torch.log(sd)-.35;t_=torch.log(x[i][:,w]+c[i]);e=(mu-t_).abs();l=((torch.exp(mu.clamp(max=4))-c[i]-x[i][:,w]).abs().mean(1)/(20*c[i][:,0])).mean()+.1*(e.detach()/lb.exp()+lb).mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step()
        if verbose and it%500==499: print('  refiner',it+1,'%.0fs'%(time.time()-t),flush=True)
    torch.save(n.state_dict(),p);return n.eval()
