from attack import *
S=np.load('../lcl_seen.npy');S=S[np.random.default_rng(0).permutation(len(S))];Pc,mb,sdh=torch.load('prior_c.pt')
for kind in ('dlinear','patchtst'):
    f=train_local(kind,S[:700]);o=torch.load(f't6_{kind}.pt');x,y,m,c,sc,a,u,v=o['v'];st,mu,lb=torch.load(f't7_{kind}.pt');b=lb.exp()*1.4
    from importlib import import_module
    # residual correlation from the shadow set needs the net; approximate by the structural one
    sd=sdh.repeat(34);Cs=torch.linalg.inv(Pc);d=Cs.diagonal().sqrt();Cc=Cs/d[:,None]/d[None]
    print(kind,'start %.4f refined %.4f'%(nmae(a,x).mean(),nmae(torch.exp(mu)-c,x).mean()),'z refined %.2f'%((torch.log(x+c)-mu)/b).std().item())
    for nm,Ci in (('I',torch.eye(816)),('C',torch.linalg.inv(Cc)),('.5',torch.linalg.inv(.5*Cc+.5*torch.eye(816)))):
        for k in (1.,2.): t=time.time();xh,u3,v3=solve(f,y,mu,b,Ci,c,.01,k,it=5,u0=mu,anneal=(3.,1.));print(kind,nm,k,'final %.4f'%nmae(xh,x).mean(),'z %.2f'%((torch.log(x+c)-u3)/v3.sqrt()).std().item(),'%.0fs'%(time.time()-t),flush=True)
