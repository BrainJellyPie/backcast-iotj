from attack import *
name=sys.argv[1];n=int(sys.argv[2]);S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];f=Public(name);D=28;T=nhours(f,D);R=816
ref=Refiner();ref.load_state_dict(torch.load('ref_all.pt'));ref.eval()
xv=torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(S[1400:1400+n])]));y=release(f,xv,D);xs=torch.tensor(S[700:900,:T]);ys=release(f,xs,D)
def base(y): c=.05*level(y);return torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c),c
ms,cs=base(ys);r=(torch.log(xs+cs)-ms).reshape(200,-1,24);mb=r.mean((0,1));sd=(r-mb).std((0,1));C,k0=corr_prior(((r-mb)/sd).flatten(1));Ci=torch.linalg.inv(C)
m,c=base(y);m=m+mb.repeat(T//24);b=sd.repeat(T//24).expand(n,T);E=lambda x:nmae(x[:,-R:].clamp(min=0),xv[:,-R:]).mean();t=time.time();slow=(100.,50.,25.,12.,6.,3.,2.,1.5,1.);zz=lambda u,v:((torch.log(xv+c)-u)/v.sqrt())[:,-R:].std().item()
xh,u,v=solve(f,y,m,b,Ci,c,.01,k0,it=14,anneal=slow,bs=8);print(name,'solve1 %.4f z %.2f'%(E(xh),zz(u,v)),'%.0fs'%(time.time()-t),flush=True)
mr,br=apply_refiner(ref,y,u,v,m,b,c);print(name,'refined %.4f'%E(torch.exp(mr)-c),'z %.2f'%zz(mr,br**2),flush=True);torch.save((xv,y,u,v,m,b,c,mr,br),f't13_{name}.pt')
I=torch.eye(T)
for k,an,it in ((1.,(10.,5.,3.,2.,1.),8),(1.5,(10.,5.,3.,2.,1.),8),(1.,(10.,5.,3.),6)): t=time.time();xh,u3,v3=solve(f,y,mr,br,I,c,.01,k,it=it,u0=mr,anneal=an,bs=8);print(name,'final k',k,an,'%.4f z %.2f'%(E(xh),zz(u3,v3)),'%.0fs'%(time.time()-t),flush=True)
xh,u4,v4=xh,u3,v3;mr2,br2=apply_refiner(ref,y,u4,v4,m,b,c);print('refined twice %.4f'%E(torch.exp(mr2)-c))
