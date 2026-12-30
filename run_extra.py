"""usage: run_extra.py mode dataset seed forecaster   modes: days | quant | round | miss | black | drift | ablate | context"""
from defend import *
mode,ds,seed,name=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4];q=.01;op,sh,va,vi=split(ds,seed);pub=name in('bolt','ttm','chronos2');NV={'bolt':16,'ttm':30,'chronos2':8}.get(name,min(60 if mode in('black','drift','miss','warm') else 100,len(vi)));ref=build_refiner(ds,seed,False);RS=2 if name in('bolt','chronos2') else 0
RES={};fn=f'res/x_{mode}_{ds}_{seed}_{name}.pkl';t0=time.time()
def put(key,x,xv,R,**k): e,c,p=scores(x[:,-R:],xv[:,-R:]);RES[key]=dict(nmae=e,corr=c,peak=p,**k);print(mode,ds,seed,name,key,'NMAE %.4f corr %.3f peak %.3f'%(e.mean(),c.mean(),p.mean()),{a:(round(float(np.mean(b)),4) if np.ndim(b)<3 else '') for a,b in k.items() if a in('unres','pred')},'| %.0fs'%(time.time()-t0),flush=True);pickle.dump(RES,open(fn,'wb'))
def attack(f,D,q,tag,xv=None,learn=True,NV=NV,mask=None,**kw):
    T=nhours(f,D);R=24*(D+6);xv=fixed(vi,NV,T) if xv is None else xv;n=250 if pub else 400;xs=draw(sh,n,T,10+seed);pr=Prior(release(f,xs,D,q),xs);y=release(f,xv,D,q);o=backcast(f,y,pr,ref,T,q,restarts=RS,mask=mask)
    w=(pr.sd.repeat(T//24)*pr.k)**2                                           # share of the prior variance that the releases leave unresolved
    unres=(o['v1']/w)[:,-R:].mean(1).numpy();g=torch.Generator().manual_seed(0);z=torch.randn(64,*o['mr'].shape,generator=g);sm=torch.exp(o['mr']+o['br']*z)-o['c'];pred=((sm-o['x2']).abs().mean(0)[:,-R:].mean(1)/o['x3'][:,-R:].mean(1)).numpy()
    put((tag,'BackCast'),o['x3'],xv,R,unres=unres,pred=pred);put((tag,'Joint smoothing only'),o['x1'],xv,R)
    if learn: xl=draw(sh,3000 if not pub else 1500,T,20+seed);yl=release(f,xl,D,q);m,_=use_net(fit_net('Transformer',yl,xl,steps=600,seed=seed),y,T//24);put((tag,'Transformer'),m,xv,R)
    return o,xv,y,pr
if mode=='days':
    f=make(name,op,seed)
    for D in ((1,2,4,7,14,28,56) if not pub else (2,7,14,28)): attack(f,D,q,D,learn=not(D==56 and False))
if mode=='quant':
    for D in (7,14):
        for nm,qs in (('P50',(.5,)),('P10/50/90',(.1,.5,.9))): attack(make(name,op,seed,qs=qs),D,q,(D,nm),learn=False)
if mode=='round':
    f=make(name,op,seed)
    for a in (.001,.01,.03,.1,.2,.4): attack(f,28,a,a)
if mode=='miss':
    f=make(name,op,seed)
    for p in (0,.25,.5,.75): mk=torch.rand(NV,28,generator=torch.Generator().manual_seed(3))>=p;attack(f,28,q,p,learn=False,mask=mk)
if mode=='context':
    for L in (168,336,504): f=train_local(name,op,sd=seed,L=L);attack(f,28,q,L,learn=False)
# ------------------------------------------------------------------ the attacker's copy of the forecaster differs from the one on the device
def mismatch_attack(ft,fa,tag,D=28,npair=400,learned=None):
    """ft makes the releases, fa is what the attacker inverts; the misfit is measured on the attacker's own pairs and becomes the noise covariance"""
    T=nhours(ft,D);R=24*(D+6);xv=fixed(vi,NV,T);y=release(ft,xv,D,q);xs=draw(sh,250,T,10+seed);pr=Prior(release(ft,xs,D,q),xs);lv=level(y);xp=draw(sh,npair,fa.L,99);e=(fwd(ft,xp)-fwd(fa,xp))[:,0]/xp.mean(1,keepdim=True).clamp(min=.05);cov=e.T@e/len(e)+torch.eye(24)*float((q*q/12/lv**2).median());W=kron_d(whiten(cov),D);obs=(y[:,:,0]/lv[:,:,None]).flatten(1)@W.T
    m,b,c=pr(y,T);x1,u,v=solve_lin(fa,obs,W,lv,m,prec(b,pr.Ci,pr.k),c,iters=12,anneal=(30.,10.,3.,1.),D=D,bs=50 if not pub else 10);mr,br=apply_refiner(ref,y,u,v,m,b,c);x2=torch.exp(mr)-c;x3,_,_=solve_lin(fa,obs,W,lv,mr,torch.diag_embed(1/br**2),c,iters=6,anneal=(3.,1.),u0=mr,D=D,bs=50 if not pub else 10)
    rel=float((e**2).mean().sqrt());put((tag,'BackCast'),x3,xv,R,misfit=rel);put((tag,'refined'),x2,xv,R,misfit=rel);put((tag,'Joint smoothing only'),x1,xv,R,misfit=rel)
class Student(nn.Module):
    """generic differentiable copy trained on (history, forecast) pairs: scale-free linear map plus a small network"""
    def __init__(s,L=168): super().__init__();s.L=L;s.Q=1;s.l=nn.Linear(L,24);s.n=nn.Sequential(nn.Linear(L,384),nn.GELU(),nn.Linear(384,256),nn.GELU(),nn.Linear(256,24));s.pub=False
    def forward(s,x): m=x.mean(-1,keepdim=True);sd=x.std(-1,keepdim=True)+.05;z=(x-m)/sd;return ((s.l(z)+s.n(z))*sd+m)[:,None]
def distil(ft,X,Y,steps=2500,wd=.05):
    torch.manual_seed(0);g=Student(ft.L);m=X.mean(1,keepdim=True);sd=X.std(1,keepdim=True)+.05;t=(Y-m)/sd;Z=(X-m)/sd;n=len(X);k=max(20,n//10);A=torch.cat([Z,torch.ones(n,1)],1)
    W=torch.linalg.solve(A.T@A+3*torch.eye(A.shape[1]),A.T@t);g.l.weight.data=W[:-1].T.clone();g.l.bias.data=W[-1].clone();g.n[-1].weight.data.zero_();g.n[-1].bias.data.zero_();opt=torch.optim.AdamW(g.n.parameters(),1e-3,weight_decay=wd);best=(9,None)
    for it in range(steps):
        i=torch.randint(k,n,(256,));l=(g.l(Z[i])+g.n(Z[i])-t[i]).pow(2).mean();opt.zero_grad();l.backward();opt.step()
        if it%50==0:
            with torch.no_grad(): v=(g.l(Z[:k])+g.n(Z[:k])-t[:k]).pow(2).mean().item()
            if v<best[0]: best=(v,{a:b.clone() for a,b in g.state_dict().items()})
    g.load_state_dict(best[1]);[p.requires_grad_(False) for p in g.parameters()];return g.eval()
class Trees(nn.Module):
    """gradient-boosted trees, one model per hour: no gradient exists for the attacker to follow"""
    def __init__(s,data,seed):
        super().__init__();import lightgbm as lgb;s.L=168;s.Q=1;r=np.random.default_rng(seed);i=r.integers(0,len(data),20000);d=r.integers(0,(data.shape[1]-192)//24,20000)*24;w=np.stack([data[a,b:b+192] for a,b in zip(i,d)]);X,m,sd=s.ft(w[:,:168]);s.m=[lgb.LGBMRegressor(n_estimators=120,num_leaves=31,learning_rate=.08,verbose=-1,n_jobs=1,objective='l1').fit(X,(w[:,168+h]-m[:,0])/sd[:,0]) for h in range(24)]
    def ft(s,x): m=x.mean(1,keepdims=True);sd=x.std(1,keepdims=True)+.05;return (x-m)/sd,m,sd
    def forward(s,x): X,m,sd=s.ft(x.numpy());return torch.tensor(np.stack([k.predict(X) for k in s.m],1)*sd+m,dtype=torch.float32)[:,None]
if mode=='black':
    ft=Trees(op,seed) if name=='trees' else make(name,op,seed);xp=draw(sh,30000,ft.L,7);yp=torch.round(fwd(ft,xp)[:,0]/q)*q
    for n in (100,300,1000,3000,10000,30000): mismatch_attack(ft,distil(ft,xp[:n],yp[:n]),n)
    look=train_local('dlinear' if name=='trees' else name,sh[:700],sd=seed+50);mismatch_attack(ft,look,'look-alike')
    T=nhours(ft,28);xl=draw(sh,3000,T,20+seed);yl=release(ft,xl,28,q);xv=fixed(vi,NV,T);yv=release(ft,xv,28,q);m,_=use_net(fit_net('Transformer',yl,xl,steps=800,seed=seed),yv,34);put(('inverter','Transformer'),m,xv,816)
if mode=='warm':                                                            # the attacker knows the architecture only: own look-alike first, then tuned on observed pairs
    import copy
    ft=make(name,op,seed);look=train_local(name,sh[:700],sd=seed+50);xp=draw(sh,30000,ft.L,7);yp=torch.round(fwd(ft,xp)[:,0]/q)*q;NV=60
    for n in (100,300,1000,3000,10000,30000):
        g=copy.deepcopy(look);[p.requires_grad_(True) for p in g.parameters()];X,Y=xp[:n],yp[:n];sd=X.std(1,keepdim=True)+.05;k=max(20,n//10);S_=int(np.clip(n*.4,400,2500));opt=torch.optim.AdamW(g.parameters(),1e-3,weight_decay=1e-3);sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=S_);best=(9,None)
        for it in range(S_):
            i=torch.randint(k,n,(min(128,n-k),));l=(((g(X[i])[:,0]-Y[i])/sd[i])**2).mean();opt.zero_grad();l.backward();opt.step();sch.step()
            if it%50==49:
                with torch.no_grad(): v=(((g(X[:k])[:,0]-Y[:k])/sd[:k])**2).mean().item()
                if v<best[0]: best=(v,{a:b.clone() for a,b in g.state_dict().items()})
        g.load_state_dict(best[1]);[p.requires_grad_(False) for p in g.parameters()];mismatch_attack(ft,g.eval(),n)
if mode=='drift':
    import copy
    fa=make(name,op,seed)
    for bits in (8,6,4):
        ft=copy.deepcopy(fa)
        for p in ft.parameters():
            if p.ndim>1: s_=p.abs().amax(-1,keepdim=True).clamp(min=1e-9)/(2**(bits-1)-1);p.data=torch.round(p/s_)*s_
        mismatch_attack(ft,fa,'int%d'%bits)
    base=make(name,op,seed);X=torch.tensor(sh[600:1200] if ds!='heapo' else sh[200:]);r=np.random.default_rng(1)          # the operator keeps training on other homes
    ft=copy.deepcopy(base);[p.requires_grad_(True) for p in ft.parameters()];opt=torch.optim.AdamW(ft.parameters(),3e-4);k=0
    for tgt in (30,100,300,1000):
        while k<tgt: i=r.integers(0,len(X),128);d=r.integers(0,(X.shape[1]-ft.L-24)//24,128)*24;w=torch.stack([X[a,b:b+ft.L+24] for a,b in zip(i,d)]);l=F.l1_loss(ft(w[:,:ft.L])[:,0],w[:,ft.L:]);opt.zero_grad();l.backward();opt.step();k+=1
        fz=copy.deepcopy(ft);[p.requires_grad_(False) for p in fz.parameters()];mismatch_attack(fz,base,'tuned %d'%tgt)
if mode=='ablate':
    f=make(name,op,seed);D=28;T=nhours(f,D);R=816;xv=fixed(vi,NV,T);y=release(f,xv,D,q);xs=draw(sh,400,T,10+seed);pr=Prior(release(f,xs,D,q),xs);u,v,m,b,c=stage1(f,y,pr,T,q)
    put('joint smoothing',torch.exp(u)-c,xv,R);mr,br=apply_refiner(ref,y,u,v,m,b,c);put('no second smoothing',torch.exp(mr)-c,xv,R);I=torch.eye(T);fin=lambda mr,br,u0:solve(f,y,mr,br,I,c,q,1.,it=6,u0=u0,anneal=(3.,1.))[0];put('full',fin(mr,br,mr),xv,R)
    # every release on its own, same prior, same solver, overlapping estimates averaged with their precision
    N=torch.zeros(NV,T);Dn=torch.zeros(NV,T);st=[T-f.L-24*(D-1-d) for d in range(D)];Cw=torch.linalg.inv(pr.C[:f.L,:f.L])
    for d,a in enumerate(st): _,uw,vw=solve(f,y[:,d:d+1],m[:,a:a+f.L],b[:,a:a+f.L],Cw,c,q,pr.k,it=8);N[:,a:a+f.L]+=uw/vw;Dn[:,a:a+f.L]+=1/vw
    uw=N/Dn;vw=1/Dn;put('one release at a time',torch.exp(uw)-c,xv,R);mw,bw=apply_refiner(ref,y,uw,vw,m,b,c);put('one release at a time + refiner',torch.exp(mw)-c,xv,R)
    _,u0,v0=solve(f,y,m,b*pr.k,I,c,q,1.,it=12,anneal=SLOW);mr0,br0=apply_refiner(ref,y,u0,v0,m,b,c);put('uncorrelated prior',fin(mr0,br0,mr0),xv,R)
    flat=torch.log(level(y)+c).expand(-1,T);_,u0,v0=solve(f,y,flat,torch.full_like(b,1.),I,c,q,1.,it=12,anneal=SLOW);mr0,br0=apply_refiner(ref,y,u0,v0,m,b,c);put('flat prior',fin(mr0,br0,mr0),xv,R)
    _,u0,v0=solve(f,y,m,b,pr.Ci,c,q,pr.k,it=12,anneal=(1.,));mr0,br0=apply_refiner(ref,y,u0,v0,m,b,c);put('no annealing',fin(mr0,br0,mr0),xv,R)
    # gradient descent instead of Gauss-Newton on the same objective
    P=prec(b,pr.Ci,pr.k);z=nn.Parameter(m.clone());o=torch.optim.Adam([z],.03);S_=400;sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,S_,.0015)
    for it in range(S_): w,_=windows(torch.exp(z)-c,f,D);r=(f(w.reshape(-1,f.L)).reshape(y.shape)-y)/(QS(q)*max(1,30*(1-it/200)));dd=z-m;l=((r**2).flatten(1).sum(1)+(dd*(P@dd[...,None])[...,0]).sum(1)).sum();o.zero_grad();l.backward();o.step();sc.step()
    zz=z.detach();mr0,br0=apply_refiner(ref,y,zz,v,m,b,c);put('Adam instead of Gauss-Newton',fin(mr0,br0,mr0),xv,R);put('Adam, first smoothing only',torch.exp(zz)-c,xv,R)
