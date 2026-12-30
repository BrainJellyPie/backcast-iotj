"""BackCast attack: first guess -> joint smoothing -> refinement -> joint smoothing.  All networks are trained on shadow homes only."""
from core import *
from scipy.linalg import toeplitz
QS=lambda q:max(q,1e-3)/12**.5
def nhours(f,D): return 24*(D-1)+24*math.ceil(f.L/24)
def level(y): return y.mean((1,2,3))[:,None].clamp(min=.02)              # published level of the household
def ctx(y,nd,half=5):
    """for every history day: the releases issued from `back` days before to `half` days after it was read, in log units of the household level"""
    B,D=y.shape[:2];sc=level(y);p=(torch.log(y.clamp(min=0)+.05*sc[:,:,None,None])-torch.log(sc)[:,:,None,None]).reshape(B,D,-1);K=p.shape[-1]
    pad=nd-D;ix=torch.arange(nd)[:,None]-pad+torch.arange(-2,8)[None];val=((ix>=0)&(ix<D)).float();z=p[:,ix.clamp(0,D-1)]*val[None,:,:,None]+0
    return torch.cat([z.reshape(B,nd,-1),val[None].expand(B,-1,-1),p.mean(1)[:,None].expand(-1,nd,-1)],-1),sc
class Guess(nn.Module):
    """day tokens -> Transformer -> 24 log-loads and their spreads per day"""
    def __init__(s,K,nd,W=128,layers=3):
        super().__init__();s.i=nn.Linear(K,W);s.p=nn.Parameter(torch.randn(nd,W)*.02);s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(W,4,256,0.,batch_first=True,norm_first=True),layers,enable_nested_tensor=False);s.c=nn.Conv1d(W,W,3,padding=1);s.o=nn.Linear(W,48)
    def forward(s,x): h=s.t(s.i(x)+s.p);h=h+F.gelu(s.c(h.transpose(1,2))).transpose(1,2);o=s.o(h);return o[...,:24].flatten(1),o[...,24:].flatten(1)
def train_guess(y,x,steps=1500,seed=0,bs=64,lr=2e-3):
    torch.manual_seed(seed);nd=x.shape[1]//24;F_,sc=ctx(y,nd);t=torch.log(x+.05*sc)-torch.log(sc);n=Guess(F_.shape[-1],nd);opt=torch.optim.AdamW(n.parameters(),lr,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    for it in range(steps):
        i=torch.randint(0,len(x),(bs,));m,b=n(F_[i]);b=b.clamp(-4,1.5);e=(m-t[i]).abs();l=((torch.exp(m.clamp(max=5))-torch.exp(t[i])).abs().mean()+.5*e.mean()+.2*(e.detach()/b.exp()+b).mean());opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step()
    return n.eval()
@torch.no_grad()
def apply_guess(n,y,nd): F_,sc=ctx(y,nd);m,b=n(F_);return m+torch.log(sc),b.clamp(-4,1.5).exp()*1.4,.05*sc      # Laplace scale -> sd
def corr_prior(R,floor=.02):
    """stationary correlation of standardised residuals (N,T) -> positive definite correlation matrix"""
    T=R.shape[1];R=(R-R.mean(1,keepdim=True)).clamp(-4,4);ac=np.array([(R[:,:T-l]*R[:,l:]).mean().item() for l in range(T)]);s2=ac[0];ac=ac/s2*np.exp(-np.arange(T)/300);w,U=np.linalg.eigh(toeplitz(ac));w=np.clip(w,floor,None);C=(U*w)@U.T;d=np.sqrt(np.diag(C));return torch.tensor(C/d[:,None]/d[None],dtype=torch.float32),float(s2**.5)
def prec(b,Ci,k=1.): return Ci[None]/(b[:,:,None]*b[:,None,:])/k**2
def solve(f,y,m,b,Ci,c,q,k=1.,it=10,u0=None,mask=None,bs=50,ja=None,anneal=(30.,10.,3.,1.),rho=None):
    o=[]
    for a in range(0,len(y),bs):
        s=slice(a,a+bs);o.append(smooth(f,y[s],m[s],prec(b[s],Ci,k),c[s],QS(q) if rho is None else rho,iters=it,jac_at=range(it) if ja is None else ja,anneal=anneal,u0=None if u0 is None else u0[s],mask=None if mask is None else mask[s]))
    return [torch.cat(z) for z in zip(*o)]
# ------------------------------------------------------------------ refinement network, shared by all forecasters
def rfeat(y,u,v,m,b,c):
    B,T=u.shape;nd=T//24;D=y.shape[1];ls=torch.log(c/.05);p=torch.log(y[:,:,y.shape[2]//2].clamp(min=0)+c[:,:,None])-ls[:,:,None];pad=nd-D;lag=[p[:,(torch.arange(nd)-pad+l).clamp(0,D-1)].reshape(B,-1) for l in range(-1,7)]
    hr=torch.arange(T)/24*2*math.pi;return torch.stack([u-ls,.5*torch.log(v)+2,m-ls,torch.log(b)+1]+lag+[torch.sin(hr).expand(B,T),torch.cos(hr).expand(B,T)],1)
class Refiner(nn.Module):
    def __init__(s,ci=14,W=64,dil=(1,2,4,8,24,48,1,3,24,72,168,1)):
        super().__init__();s.i=nn.Conv1d(ci,W,5,padding=2);s.b=nn.ModuleList([nn.ModuleList([nn.GroupNorm(4,W),nn.Conv1d(W,2*W,3,padding=k,dilation=k),nn.Conv1d(W,W,1)]) for k in dil]);s.o=nn.Conv1d(W,2,1);nn.init.zeros_(s.o.weight);nn.init.zeros_(s.o.bias)
    def forward(s,x):
        h=s.i(x)
        for n,c,p in s.b: a,b=c(n(h)).chunk(2,1);h=h+p(torch.tanh(a)*torch.sigmoid(b))
        return s.o(h)
def train_refiner(sets,steps=1500,seed=0,bs=16,lr=3e-3,days=16,init=None):
    """sets: list of (x,y,u,v,m,b,c) solved on shadow homes, one entry per forecaster"""
    torch.manual_seed(seed);X=[rfeat(*s[1:]) for s in sets];n=Refiner(X[0].shape[1])
    if init is not None: n.load_state_dict(init)
    opt=torch.optim.AdamW(n.parameters(),lr,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    for it in range(steps):
        k=int(torch.randint(0,len(sets),(1,)));x,y,u,v,m,b,c=sets[k];i=torch.randint(0,len(x),(bs,));a=int(torch.randint(0,u.shape[1]//24-days+1,(1,)))*24;w=slice(a,a+24*days)
        o=n(X[k][i][:,:,w]);sd=v[i][:,w].sqrt();mu=u[i][:,w]+sd*o[:,0];lb=o[:,1]+torch.log(sd)-.35;t=torch.log(x[i][:,w]+c[i]);e=(mu-t).abs();l=((torch.exp(mu.clamp(max=4))-c[i]-x[i][:,w]).abs().mean(1)/(20*c[i][:,0])).mean()+.1*(e.detach()/lb.exp()+lb).mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step();sch.step()
    return n.eval()
@torch.no_grad()
def apply_refiner(n,y,u,v,m,b,c): o=torch.cat([n(z) for z in rfeat(y,u,v,m,b,c).split(64)]);sd=v.sqrt();return u+sd*o[:,0],(o[:,1]-.35).clamp(-4,3).exp()*sd*1.4
