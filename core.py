"""BackCast core: forecasters, releases, joint inversion by iterated smoothing."""
import os,sys,time,math,json,pickle,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
torch.set_num_threads(int(os.environ.get('NT','1')))
H=24;WT=os.environ.get('BC_WEIGHTS','../weights/')
# ------------------------------------------------------------------ forecasters
class Local(nn.Module):
    """forecasters trained by the operator on its own households (reversible instance normalisation)"""
    def __init__(s,kind,L=168):
        super().__init__();s.k=kind;s.L=L;s.Q=1
        if kind=='dlinear': s.a=nn.Linear(L,H);s.b=nn.Linear(L,H)
        if kind=='mlp': s.n=nn.Sequential(nn.Linear(L,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,H))
        if kind=='patchtst': s.e=nn.Linear(24,64);s.p=nn.Parameter(torch.randn(13,64)*.02);s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,0.,batch_first=True,norm_first=True),2,enable_nested_tensor=False);s.h=nn.Linear(13*64,H)
    def forward(s,x):
        m=x.mean(-1,keepdim=True);sd=x.std(-1,keepdim=True)+.05*s.unit if hasattr(s,'unit') else x.std(-1,keepdim=True)+.05;z=(x-m)/sd
        if s.k=='dlinear': tr=F.avg_pool1d(F.pad(z[:,None],(12,12),mode='replicate'),25,1)[:,0];o=s.a(tr)+s.b(z-tr)
        elif s.k=='mlp': o=s.n(z)
        else: o=s.h(s.t(s.e(z.unfold(1,24,12))+s.p).flatten(1))
        return (o*sd+m)[:,None]
def train_local(kind,data,steps=1500,sd=0,L=168,bs=256):
    torch.manual_seed(sd);f=Local(kind,L);opt=torch.optim.AdamW(f.parameters(),1e-3);r=np.random.default_rng(sd);X=torch.tensor(data);nd=(X.shape[1]-L-H)//24
    for it in range(steps):
        i=r.integers(0,len(X),bs);d=r.integers(0,nd,bs)*24;w=torch.stack([X[a,b:b+L+H] for a,b in zip(i,d)]);l=F.l1_loss(f(w[:,:L])[:,0],w[:,L:]);opt.zero_grad();l.backward();opt.step()
    f=f.eval();[p.requires_grad_(False) for p in f.parameters()];return f
class Public(nn.Module):
    """public forecasters used as released, no training on any household"""
    def __init__(s,name,qs=(.5,),L=168):
        super().__init__();s.name=name;s.L=L;s.qs=qs;s.Q=len(qs)
        if name=='ttm':
            from tsfm_public.models.tinytimemixer import TinyTimeMixerForPrediction as T
            s.m=T.from_pretrained(WT+'granite-timeseries-ttm-r2').eval();s.L=512
        elif name=='moirai2':
            from moirai_lite import load;s.m=load()
        else:
            from chronos import BaseChronosPipeline
            s.m=BaseChronosPipeline.from_pretrained(WT+{'bolt':'chronos-bolt-tiny','boltS':'chronos-bolt-small','chronos2':'chronos-2-small'}[name],device_map='cpu',dtype=torch.float32).model.eval()
            q=list(s.m.config.chronos_config['quantiles']);s.ix=[min(range(len(q)),key=lambda k:abs(q[k]-a)) for a in qs]
        [p.requires_grad_(False) for p in s.parameters()]
    def forward(s,x):
        if s.name=='ttm': return s.m(past_values=x[...,None]).prediction_outputs[:,:H,0][:,None]
        if s.name=='chronos2': return s.m(context=x,num_output_patches=2).quantile_preds[:,s.ix,:H]
        if s.name=='moirai2': return s.m(x,s.qs)
        return s.m(context=x).quantile_preds[:,s.ix,:H]
@torch.no_grad()
def fwd(f,x,bs=512): return torch.cat([f(x[i:i+bs]) for i in range(0,len(x),bs)])
def jac(f,x,bs=64):
    """value and Jacobian: x (N,L) -> y (N,Q,H), J (N,QH,L)"""
    Y,JJ=[],[]
    for i in range(0,len(x),bs):
        z=x[i:i+bs].detach().requires_grad_(True);y=f(z);o=y.flatten(1);n=o.shape[1];J=torch.zeros(len(z),n,z.shape[1])
        for k in range(n): J[:,k]=torch.autograd.grad(o[:,k].sum(),z,retain_graph=k<n-1)[0]
        Y.append(y.detach());JJ.append(J)
    return torch.cat(Y),torch.cat(JJ)
def windows(x,f,D):
    """x (B,T) ends at the last hour read by the last release"""
    T=x.shape[1];st=[T-f.L-24*(D-1-d) for d in range(D)];return torch.stack([x[:,a:a+f.L] for a in st],1),st
def release(f,x,D,q=.01,noise=None):
    w,_=windows(x,f,D);y=fwd(f,w.reshape(-1,f.L)).reshape(len(x),D,f.Q,H)
    if noise is not None: y=y+noise
    return torch.round(y/q)*q if q else y
# ------------------------------------------------------------------ joint inversion
def smooth(f,y,m,P,c,rho,iters=6,jac_at=(0,2),u0=None,mask=None,want_var=True,verbose=0,anneal=(30.,5.,1.)):
    """MAP of u=log(x+c) under  y_d = f(window_d(x)) + N(0,rho^2),  u ~ N(m, P^-1).   y (B,D,Q,H); m (B,T); P (B,T) or (B,T,T); c (B,1); rho scalar or (B,1).
    Gauss-Newton with a frozen Jacobian between refreshes (chord steps) and per-household damping."""
    B,D=y.shape[:2];T=m.shape[1];u=(m if u0 is None else u0).clone();rho=torch.as_tensor(rho,dtype=torch.float32)
    rho=rho.expand(B,1) if rho.ndim==0 else rho;P=torch.diag_embed(P) if P.ndim==2 else P;mk=torch.ones(B,D) if mask is None else mask.float()
    X=lambda u:(torch.exp(u)-c).clamp(min=0) if False else torch.exp(u)-c
    def resid(u): w,st=windows(X(u),f,D);v=fwd(f,w.reshape(-1,f.L)).reshape(y.shape);return (y-v)*mk[:,:,None,None],st
    def obj(r,u,rh): d=u-m;return (r.flatten(1)**2).sum(1)/rh[:,0]**2+(d*(P@d[...,None])[...,0]).sum(1)
    Hd=None;mu=torch.full((B,),1e-3);r,st=resid(u)
    for it in range(iters):
        rh=rho*anneal[min(it,len(anneal)-1)]
        if it in jac_at:
            w,_=windows(X(u),f,D);_,J=jac(f,w.reshape(-1,f.L));J=J.reshape(B,D,-1,f.L)*mk[:,:,None,None]
            A=torch.einsum('bdki,bdkj->bdij',J,J);Gx=torch.zeros(B,T,T)
            for d,a in enumerate(st): Gx[:,a:a+f.L,a:a+f.L]+=A[:,d]
        g=torch.exp(u);G=Gx*g[:,:,None]*g[:,None,:]
        o0=obj(r,u,rh);b=torch.zeros(B,T);v=torch.einsum('bdki,bdk->bdi',J,r.flatten(2))
        for d,a in enumerate(st): b[:,a:a+f.L]+=v[:,d]
        b=b*g;rhs=b/rh**2-(P@(u-m)[...,None])[...,0];K=G/rh[...,None]**2+P
        for tr in range(3):
            dg=torch.diagonal(K,dim1=1,dim2=2);C=torch.linalg.cholesky(K+torch.diag_embed(dg*mu[:,None]));s=torch.cholesky_solve(rhs[...,None],C)[...,0];s=s.clamp(-2,2);un=u+s;un=torch.maximum(un,torch.log(c*1.02));rn,_=resid(un);on=obj(rn,un,rh);ok=on<o0
            u=torch.where(ok[:,None],un,u);r=torch.where(ok[:,None,None,None],rn,r);mu=torch.where(ok,mu*.3,mu*10).clamp(1e-6,1e3)
            if verbose: print('   it',it,tr,'obj',round(o0.mean().item(),1),'->',round(on.mean().item(),1),'ok',ok.float().mean().item(),'rms resid',(r**2).mean().sqrt().item())
            if ok.float().mean()>.7: break
            o0=torch.where(ok,on,o0);rhs=torch.where(ok[:,None],torch.zeros_like(rhs),rhs)
    out=[X(u),u]
    if want_var: g=torch.exp(u);G=Gx*g[:,:,None]*g[:,None,:];C=torch.linalg.cholesky(G/rho[...,None]**2+P);out.append(torch.diagonal(torch.cholesky_inverse(C),dim1=1,dim2=2))
    return out
def nmae(a,b): return ((a.clamp(min=0)-b).abs().mean(1)/b.mean(1)).numpy()
def scores(a,b):
    a=a.clamp(min=0);dm=lambda x:(x.reshape(len(x),-1,24)-x.reshape(len(x),-1,24).mean(1,keepdim=True)).reshape(len(x),-1).numpy();A,B=dm(a),dm(b)
    c=np.array([np.corrcoef(p,g)[0,1] if p.std()>1e-6 else 0. for p,g in zip(A,B)]);k=np.array([(p.reshape(-1,24).argmax(1)==g.reshape(-1,24).argmax(1)).mean() for p,g in zip(a.numpy(),b.numpy())])
    return nmae(a,b),np.nan_to_num(c),k
