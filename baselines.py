"""Fourteen comparison attacks, all trained and tuned on the same shadow homes as BackCast."""
from attack import *
def day_reads(y,nd):
    B,D=y.shape[:2];mid=y[:,:,y.shape[2]//2];pad=nd-D                         # release d is issued right after history day d+pad and predicts the day after it
    first=lambda k:mid[:,:1].expand(-1,k,-1)
    return {'Mean profile':mid.mean(1).repeat(1,nd),'Same-day forecast':torch.cat([first(pad+1),mid[:,:-1]],1).reshape(B,-1),'Next-day forecast':torch.cat([first(pad),mid],1).reshape(B,-1)}
def ridge(ys,xs,yv,lam=30.):
    nd=xs.shape[1]//24;f=lambda y:(ctx(y,nd)[0].exp().clamp(max=20) if False else torch.cat([lin(y,nd),torch.ones(len(y),nd,1)],-1))
    def lin(y,nd): B,D=y.shape[:2];p=(y/level(y)[:,:,None,None]).reshape(B,D,-1);pad=nd-D;ix=(torch.arange(nd)[:,None]-pad+torch.arange(-2,8)[None]);v=((ix>=0)&(ix<D)).float();return torch.cat([(p[:,ix.clamp(0,D-1)]*v[None,:,:,None]).reshape(B,nd,-1),v[None].expand(B,-1,-1)],-1)
    A=f(ys).reshape(-1,f(ys[:1]).shape[-1]);Y=(xs/level(ys)).reshape(-1,24);W=torch.linalg.solve(A.T@A+lam*torch.eye(A.shape[1]),A.T@Y);return ((f(yv)@W).reshape(len(yv),-1)*level(yv)).clamp(min=0)
class Net(nn.Module):
    def __init__(s,kind,K,nd,W=128):
        super().__init__();s.k=kind;s.nd=nd;s.i=nn.Linear(K,W);s.o=nn.Linear(W,48);s.p=nn.Parameter(torch.randn(nd,W)*.02)
        enc=lambda w,l:nn.TransformerEncoder(nn.TransformerEncoderLayer(w,4,2*w,0.,batch_first=True,norm_first=True),l,enable_nested_tensor=False)
        if kind=='MLP': s.m=nn.Sequential(nn.GELU(),nn.Linear(W,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,W))
        if kind=='GRU': s.m=nn.GRU(W,W//2,batch_first=True,bidirectional=True,num_layers=2)
        if kind=='TCN': s.m=nn.ModuleList([nn.Conv1d(W,W,3,padding=2**i,dilation=2**i) for i in range(4)])
        if kind=='Transformer': s.m=enc(W,3)
        if kind=='iTransformer': s.c=nn.Linear(K,48);s.i=nn.Linear(nd,W);s.m=enc(W,2);s.o=nn.Linear(W,nd);s.q=nn.Linear(48,48)
        if kind=='ModernTCN':                                               # day tokens, large depth-wise kernels
            s.dw=nn.ModuleList([nn.Conv1d(W,W,13,padding=6,groups=W) for _ in range(4)]);s.nm=nn.ModuleList([nn.GroupNorm(4,W) for _ in range(4)]);s.pw=nn.ModuleList([nn.Sequential(nn.Conv1d(W,2*W,1),nn.GELU(),nn.Conv1d(2*W,W,1)) for _ in range(4)])
    def forward(s,x):
        if s.k=='iTransformer': z=s.c(x).transpose(1,2);o=s.q((s.o(s.m(s.i(z)))+z).transpose(1,2));return o[...,:24].flatten(1),o[...,24:].flatten(1)
        h=s.i(x)+(s.p if s.k!='MLP' else 0)
        if s.k=='GRU': h=s.m(h)[0]
        elif s.k=='TCN':
            z=h.transpose(1,2)
            for c in s.m: z=z+F.gelu(c(z))
            h=z.transpose(1,2)
        elif s.k=='ModernTCN':
            z=h.transpose(1,2)
            for d,n,p in zip(s.dw,s.nm,s.pw): z=z+p(n(d(z)))
            h=z.transpose(1,2)
        else: h=s.m(h)
        o=s.o(h);return o[...,:24].flatten(1),o[...,24:].flatten(1)
def fit_net(kind,ys,xs,steps=900,seed=0,bs=64,lr=2e-3):
    torch.manual_seed(seed);nd=xs.shape[1]//24;X,sc=ctx(ys,nd);t=torch.log(xs+.05*sc)-torch.log(sc);n=Net(kind,X.shape[-1],nd);opt=torch.optim.AdamW(n.parameters(),lr,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    for it in range(steps):
        i=torch.randint(0,len(xs),(bs,));m,b=n(X[i]);b=b.clamp(-4,1.5);e=(m-t[i]).abs();l=(torch.exp(m.clamp(max=5))-torch.exp(t[i])).abs().mean()+.3*e.mean()+.2*(e.detach()/b.exp()+b).mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step()
    return n.eval()
@torch.no_grad()
def use_net(n,y,nd): X,sc=ctx(y,nd);m,b=n(X);return (torch.exp(m)*sc-.05*sc).clamp(min=0),b.clamp(-4,1.5).exp()     # load, spread in log units
# ------------------------------------------------------------------ generative priors on load histories, one per data set (no forecaster inside)
def tfeat(t): k=torch.exp(torch.linspace(0,6,16));a=t[:,None]*k[None]*math.pi;return torch.cat([a.sin(),a.cos()],1)
class Eps(nn.Module):
    """hourly denoiser; cond channels are zero for the unconditional prior"""
    def __init__(s,cc=0,W=48,dil=(1,2,4,8,24,48,1,3,24,72)):
        super().__init__();s.i=nn.Conv1d(1+cc+2,W,5,padding=2);s.t=nn.Sequential(nn.Linear(32,W),nn.GELU(),nn.Linear(W,W));s.b=nn.ModuleList([nn.ModuleList([nn.GroupNorm(4,W),nn.Conv1d(W,2*W,3,padding=k,dilation=k),nn.Conv1d(W,W,1)]) for k in dil]);s.o=nn.Conv1d(W,1,1)
    def forward(s,x,t,c=None):
        T=x.shape[1];h=torch.arange(T)/24*2*math.pi;z=[x[:,None],h.sin().expand(len(x),1,T),h.cos().expand(len(x),1,T)]+([c] if c is not None else []);h=s.i(torch.cat(z,1))+s.t(tfeat(t))[...,None]
        for n,c_,p in s.b: a,b=c_(n(h)).chunk(2,1);h=h+p(torch.tanh(a)*torch.sigmoid(b))
        return s.o(h)[:,0]
def nz(x): sc=x.mean(1,keepdim=True).clamp(min=.02);return torch.log(x/sc+.05)
MU,SD=-.35,.75                                                              # rough location and scale of log load around the level
def ab(t): return torch.cos(t*math.pi/2*.998)**2                            # cosine schedule, alpha-bar
def fit_eps(xs,steps=1500,seed=0,cond=None,bs=32,lr=2e-3,days=16):
    torch.manual_seed(seed);u=(nz(xs) if cond is None else cond[1]);u=(u-MU)/SD;n=Eps(0 if cond is None else cond[0].shape[1]);opt=torch.optim.AdamW(n.parameters(),lr,weight_decay=1e-3);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    for it in range(steps):
        i=torch.randint(0,len(u),(bs,));a=int(torch.randint(0,u.shape[1]//24-days+1,(1,)))*24;w=slice(a,a+24*days);t=torch.rand(bs);A=ab(t)[:,None];e=torch.randn(bs,24*days);x=A.sqrt()*u[i][:,w]+(1-A).sqrt()*e;l=F.mse_loss(n(x,t,None if cond is None else cond[0][i][:,:,w]),e);opt.zero_grad();l.backward();opt.step();sch.step()
    [p.requires_grad_(False) for p in n.parameters()];return n.eval()
def cond_ch(y,nd): p,sc=ctx(y,nd);B=len(y);Q=y.shape[2];z=p[...,:240*Q].reshape(B,nd,10,Q,24)[:,:,:,Q//2];return z.permute(0,2,1,3).reshape(B,10,nd*24)
@torch.no_grad()
def csdi(n,y,nd,S=24,k=9,seed=0):                                            # conditional diffusion (CSDI): median of k samples
    torch.manual_seed(seed);c=cond_ch(y,nd);sc=level(y);o=[]
    for _ in range(k):
        x=torch.randn(len(y),nd*24)
        for s in range(S,0,-1):
            t,t1=torch.tensor(s/S),torch.tensor((s-1)/S);A,B=ab(t),ab(t1);e=torch.cat([n(x[i:i+64],t.expand(len(x[i:i+64])),c[i:i+64]) for i in range(0,len(x),64)]);x0=((x-(1-A).sqrt()*e)/A.sqrt()).clamp(-4,6);sg=((1-B)/(1-A)*(1-A/B)).clamp(min=0).sqrt();x=B.sqrt()*x0+(1-B-sg**2).clamp(min=0).sqrt()*e+sg*torch.randn_like(x)
        o.append((torch.exp(x*SD+MU)-.05)*sc)
    return torch.stack(o).median(0)[0].clamp(min=0)
def dps(n,f,y,T,q,S=100,zeta=.6,seed=0,bs=20):                               # diffusion posterior sampling with the joint likelihood of all releases
    out=[];torch.manual_seed(seed)
    for a in range(0,len(y),bs):
        yy=y[a:a+bs];B,D=yy.shape[:2];sc=level(yy);x=torch.randn(B,T)
        for s in range(S,0,-1):
            t,t1=torch.tensor(s/S),torch.tensor((s-1)/S);A,Bt=ab(t),ab(t1);z=x.detach().requires_grad_(True);e=n(z,t.expand(B));x0=((z-(1-A).sqrt()*e)/A.sqrt()).clamp(-4,4.5);h=((torch.exp(x0*SD+MU)-.05)*sc).clamp(min=0);w,_=windows(h,f,D);r=((f(w.reshape(-1,f.L)).reshape(yy.shape)-yy)/sc[:,:,None,None]);n2=(r**2).sum((1,2,3)).sqrt();g=torch.autograd.grad(n2.sum(),z)[0]
            with torch.no_grad(): sg=((1-Bt)/(1-A)*(1-A/Bt)).clamp(min=0).sqrt();x=(Bt.sqrt()*x0.detach()+(1-Bt-sg**2).clamp(min=0).sqrt()*e.detach()+(sg*torch.randn_like(x) if s>1 else 0)-zeta*g/g.norm(dim=1,keepdim=True).clamp(min=1e-6)*n2.detach()[:,None].clamp(max=20)).clamp(-5,4.5)
        out.append(((torch.exp(x*SD+MU)-.05)*sc).clamp(min=0))
    return torch.cat(out)
class VAE(nn.Module):                                                        # 7-day window prior for latent inversion (GMI)
    def __init__(s,L,Z=48): super().__init__();s.e=nn.Sequential(nn.Linear(L,384),nn.GELU(),nn.Linear(384,2*Z));s.d=nn.Sequential(nn.Linear(Z,384),nn.GELU(),nn.Linear(384,384),nn.GELU(),nn.Linear(384,L));s.Z=Z
def fit_vae(xs,L,steps=2500,seed=0):
    torch.manual_seed(seed);v=VAE(L);opt=torch.optim.AdamW(v.parameters(),1e-3)
    for it in range(steps):
        i=torch.randint(0,len(xs),(128,));a=int(torch.randint(0,(xs.shape[1]-L)//24+1,(1,)))*24;u=(nz(xs[i][:,a:a+L])-MU)/SD;m,s=v.e(u).chunk(2,1);z=m+torch.randn_like(m)*s.mul(.5).exp();l=((v.d(z)-u)**2).mean()+.02*(.5*(m**2+s.exp()-1-s)).mean();opt.zero_grad();l.backward();opt.step()
    [p.requires_grad_(False) for p in v.parameters()];return v.eval()
def isp(z): return torch.log(torch.expm1(z.clamp(min=.01)))
def overlap(z,st,T): o=torch.zeros(len(z),T);c=torch.zeros(1,T);L=z.shape[-1];[(o[:,a:a+L].add_(z[:,k]),c[:,a:a+L].add_(1)) for k,a in enumerate(st)];return o/c.clamp(min=1)
def per_window(f,y,T,q,init=None,bounds=None,steps=200,lr=.05,tv=.05,vae=None,bs=20):
    """every release inverted on its own (DLG / GMI / TS-Inverse), overlapping estimates averaged"""
    out=[]
    for a in range(0,len(y),bs):
        yy=y[a:a+bs];B,D=yy.shape[:2];L=f.L;st=[T-L-24*(D-1-d) for d in range(D)];sc=level(yy);prof=yy[:,:,yy.shape[2]//2].mean(1).repeat(1,math.ceil(T/24))[:,:T].clamp(min=.01);z0=prof if init is None else init[a:a+bs];w0=torch.stack([z0[:,s:s+L] for s in st],1)
        if vae is None: p=nn.Parameter(isp(w0).clone());dec=lambda:F.softplus(p)
        else: p=nn.Parameter(torch.zeros(B,D,vae.Z));dec=lambda:((torch.exp((vae.d(p)*SD+MU).clamp(max=4))-.05)*sc[:,:,None]).clamp(min=0)
        opt=torch.optim.Adam([p],lr);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,lr*.05)
        if bounds is not None: bd=bounds[a:a+bs];lo=torch.stack([(z0*torch.exp(-1.3*bd))[:,s:s+L] for s in st],1);hi=torch.stack([(z0*torch.exp(1.3*bd)+.02*sc)[:,s:s+L] for s in st],1)
        for it in range(steps):
            z=dec();l=((f(z.reshape(-1,L)).reshape(yy.shape)-yy).abs().mean((1,2,3))*10).sum()
            if vae is None: l=l+tv*(z[...,1:]-z[...,:-1]).abs().mean((1,2)).sum()
            else: l=l+.01*(p**2).mean((1,2)).sum()
            if bounds is not None: l=l+2*(F.relu(lo-z)+F.relu(z-hi)).mean((1,2)).sum()+.1*(z[...,24:]-z[...,:-24]).abs().mean((1,2)).sum()
            opt.zero_grad();l.backward();opt.step();sch.step()
        out.append(overlap(dec().detach(),st,T))
    return torch.cat(out)
