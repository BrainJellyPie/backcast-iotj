"""usage: run_def.py dataset seed forecaster group   -> strongest attack against each release mechanism, and what the mechanism costs"""
from defend import *
ds,seed,name,grp=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4];D,q=28,.01;op,sh,va,vi=split(ds,seed);f=make(name,op,seed);assert f.L==168;T=nhours(f,D);nd=T//24;NV=100;ref=build_refiner(ds,seed,False);pub=isinstance(f,Public)
Tl=T+24;xo,xs,xv=draw(op,700,Tl,5),draw(sh,1500,Tl,6),fixed(vi,NV,Tl);lv=lambda x:x[:,:168].mean(1).clamp(min=.05);Lo,Ls,Lv=lv(xo),lv(xs),lv(xv)
rel=lambda x:release(f,x[:,:-24],D,0)[:,:,0];yo,ys,yv=rel(xo),rel(xs),rel(xv);act=torch.stack([xv[:,168+24*d:192+24*d] for d in range(D)],1);S=yo/Lo[:,None,None];Ao=torch.stack([xo[:,168+24*d:192+24*d] for d in range(D)],1)/Lo[:,None,None];rv=float((RV(q)/Ls**2).median())
G1={'none':[Identity()],'few':[FewNumbers(a,b) for a,b in ((16,1),(16,2),(8,2),(16,4),(24,7),(16,7),(8,7),(4,7),(4,14))],'gauss':[WaterFill(t) for t in (.003,.01,.03,.08)],'laplace':[White(a,'laplace') for a in (.05,.1,.2,.3)],'round':[Round(a) for a in (.1,.25,.5,.75)],'ma':[MA(w) for w in (3,7,14,28)],'hold':[Hold(w) for w in (2,4,7,14)],'lowrank':[LowRank(k) for k in (12,6,3)],'code':[Codebook(k) for k in (1024,256,64,16)],'fourier':[Fourier(a) for a in (.05,.15,.3)],'ar':[AR(a) for a in (.05,.1,.2)],'input':[InputNoise(a) for a in (.25,.5,1.)],'fewS':[FewNumbers(a,b) for a,b in ((16,2),(16,4),(16,7),(16,14))],'few14':[FewNumbers(a,b) for a,b in ((16,14),(24,14),(16,28))],'holdS':[Hold(w) for w in (2,4,7,14)],'codeS':[Codebook(k) for k in (1024,64)],'lapS':[White(a,'laplace') for a in (.1,.2)]}
par=lambda M:M.r/M.w if isinstance(M,FewNumbers) else M.a if isinstance(M,White) else M.th if isinstance(M,WaterFill) else getattr(M,'a',getattr(M,'w',getattr(M,'k',0)))
fn=f'res/def_{ds}_{seed}_{name}_{grp}.pkl';RES=[]
for g_ in grp.split('+'):
    for M in G1[g_]:
        t0=time.time();M.fit(S,Ao) if isinstance(M,FewNumbers) else M.fit(S);g=torch.Generator().manual_seed(100+seed)
        def go(x,y,L):
            if isinstance(M,InputNoise): u=torch.rand(x[:,:-24].shape,generator=g)-.5;n=-M.a/2**.5*u.sign()*torch.log1p(-2*u.abs().clamp(max=.4999999));xn=(x[:,:-24]+n*L[:,None]).clamp(min=0);z=release(f,xn,D,0)[:,:,0]/L[:,None,None]
            else: z=M.release(y/L[:,None,None],g)
            return torch.round((z*L[:,None,None]).clamp(min=0)/q)*q                                # published in kWh
        zs,zv=go(xs,ys,Ls),go(xv,yv,Lv);tr=xs[:,:T];tv=xv[:,:T];Y,Yv=zs[:,:,None],zv[:,:,None]
        c_=((zv-act).abs().mean((1,2))/act.mean((1,2))).numpy();agg=float((zv.sum(0)-act.sum(0)).abs().mean()/act.sum(0).mean());rm=float((zv-act).pow(2).mean((1,2)).sqrt().div(act.mean((1,2))).mean())
        A={k:v for k,v in day_reads(Yv,nd).items()};A['Ridge']=ridge(Y,tr,Yv)
        for k in('TCN',): A[k]=use_net(fit_net(k,Y,tr,steps=500,seed=seed),Yv,nd)[0]
        pr=Prior(Y[:500],tr[:500]);m,b,c=pr(Yv,T);obs,W=M.view(zv/Lv[:,None,None],D,1. if M.pure else rv);sc=(Lv/RV(q)**.5)[:,None] if M.pure else None;P=prec(b,pr.Ci,pr.k);x1,u,v=solve_lin(f,obs,W,Lv[:,None],m,P,c,iters=12,anneal=(100.,30.,10.,3.,1.),D=D,sc=sc)
        mr,br=apply_refiner(ref,Yv,u,v,m,b,c);x3,_,_=solve_lin(f,obs,W,Lv[:,None],mr,torch.diag_embed(1/br**2),c,iters=6,anneal=(3.,1.),u0=mr,D=D,sc=sc);A['Joint smoothing only']=x1;A['BackCast refined']=torch.exp(mr)-c;A['BackCast']=x3
        E={k:scores(x[:,:T],tv) for k,x in A.items()};mean={k:float(e[0].mean()) for k,e in E.items()};bk=min(mean,key=mean.get);r=dict(mech=g_,rw=(getattr(M,'r',None),getattr(M,'w',None)),unres=float((v/(pr.sd.repeat(T//24)*pr.k)**2)[:,:T].mean()),cls=type(M).__name__,par=float(par(M)),bits=getattr(M,'bits',None),cost=c_,cost_rmse=rm,agg=agg,att=mean,best=bk,e=E[bk][0],corr=float(E[bk][1].mean()),peak=float(E[bk][2].mean()),e_bc=E['BackCast'][0],rec=A[bk].numpy().astype(np.float32),z=zv.numpy().astype(np.float32));RES.append(r)
        print(ds,seed,name,g_,round(r['par'],4),'forecast err %.4f agg %.4f | best attack %s %.4f corr %.3f peak %.3f | BackCast %.4f TCN %.4f'%(c_.mean(),agg,bk,mean[bk],r['corr'],r['peak'],mean['BackCast'],mean['TCN']),'bits %.1f'%r['bits'] if r['bits'] else '','%.0fs'%(time.time()-t0),flush=True);pickle.dump(RES,open(fn,'wb'))
