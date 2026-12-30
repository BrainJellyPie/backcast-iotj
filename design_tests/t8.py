from attack import *
name=sys.argv[1];D=28;q=.01;NS=int(sys.argv[2]);NR=int(sys.argv[3]);NV=int(sys.argv[4])
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];f=train_local(name,S[:700]) if name in('dlinear','mlp','patchtst') else Public(name);T=nhours(f,D);nd=T//24;R=816
r=np.random.default_rng(1)
def draw(sh,n): i=r.integers(0,len(sh),n);d=r.integers(0,(8736-T)//24,n)*24;return torch.tensor(np.stack([sh[a,b:b+T] for a,b in zip(i,d)]))
sh=S[700:1400];x1=draw(sh[:450],NS);x2=draw(sh[450:],NR);xv=torch.tensor(np.stack([v[24*(20+5*(k%50)):][:T] for k,v in enumerate(S[1400:1400+NV])]));t=time.time()
y1,y2,yv=[release(f,z,D,q) for z in (x1,x2,xv)];print('release %.0fs'%(time.time()-t),flush=True);E=lambda x:nmae(x[:,-R:],xv[:,-R:]).mean()
g=train_guess(y1,x1);m2,b2,c2=apply_guess(g,y2,nd);mv,bv,cv=apply_guess(g,yv,nd);print(name,'first guess %.4f'%E(torch.exp(mv)-cv),'%.0fs'%(time.time()-t),flush=True)
C,k0=corr_prior((torch.log(x2+c2)-m2)/b2);Ci=torch.linalg.inv(C);print('residual scale',k0)
for it in (6,10): xh,u,v=solve(f,yv,mv,bv,Ci,cv,q,k0,it=it);print(name,'joint from guess it',it,'%.4f'%E(xh),'z %.2f'%((torch.log(xv+cv)-u)/v.sqrt())[:,-R:].std().item(),'%.0fs'%(time.time()-t),flush=True)
_,u2,v2=solve(f,y2,m2,b2,Ci,c2,q,k0,it=10);torch.save(dict(sh=(x2,y2,u2,v2,m2,b2,c2),va=(xv,yv,u,v,mv,bv,cv),Ci=Ci),f't8_{name}.pt')
n=train_refiner([(x2,y2,u2,v2,m2,b2,c2)],1200);mr,br=apply_refiner(n,yv,u,v,mv,bv,cv);print(name,'refined %.4f'%E(torch.exp(mr)-cv),'%.0fs'%(time.time()-t),flush=True)
mr2,br2=apply_refiner(n,y2,u2,v2,m2,b2,c2);C3,k3=corr_prior((torch.log(x2+c2)-mr2)/br2)
for k in (.5,1.,2.): xh,u3,v3=solve(f,yv,mr,br,torch.linalg.inv(C3),cv,q,k3*k,it=5,u0=mr,anneal=(3.,1.));print(name,'final k',k,'%.4f'%E(xh),'z %.2f'%((torch.log(xv+cv)-u3)/v3.sqrt())[:,-R:].std().item(),'%.0fs'%(time.time()-t),flush=True)
