from defend import *
op,sh,va,vi=split('lcl',0);f=make('dlinear',op,0);D,q,T=28,.01,816;Tl=T+24;ref=build_refiner('lcl',0,False);NV=60;act_=lambda x:torch.stack([x[:,168+24*d:192+24*d] for d in range(D)],1);lv=lambda x:x[:,:168].mean(1).clamp(min=.05)
xo,xs,xv=draw(op,700,Tl,5),draw(sh,1500,Tl,6),fixed(va,NV,Tl);rel=lambda x:release(f,x[:,:-24],D,0)[:,:,0];yo,ys,yv=rel(xo),rel(xs),rel(xv);Lo,Ls,Lv=lv(xo),lv(xs),lv(xv);S=yo/Lo[:,None,None];Ao=act_(xo)/Lo[:,None,None];act=act_(xv);rv=float((RV(q)/Ls**2).median())
def test(tag,M):
    t=time.time();M.fit(S,Ao) if isinstance(M,(UsefulFill,FewNumbers)) else M.fit(S);g=torch.Generator().manual_seed(3);go=lambda y,L:torch.round((M.release(y/L[:,None,None],g)*L[:,None,None]).clamp(min=0)/q)*q;zs,zv=go(ys,Ls),go(yv,Lv);bits=getattr(M,'last_bits',None);Y,Yv=zs[:,:,None],zv[:,:,None];tr,tv=xs[:,:T],xv[:,:T];cost=((zv-act).abs().mean((1,2))/act.mean((1,2))).mean().item()
    A={'ridge':ridge(Y,tr,Yv),'tcn':use_net(fit_net('TCN',Y,tr,steps=500),Yv,34)[0]};pr=Prior(Y[:500],tr[:500]);m,b,c=pr(Yv,T);obs,W=M.view(zv/Lv[:,None,None],D,1. if M.pure else rv);sc=(Lv/RV(q)**.5)[:,None] if M.pure else None;x1,u,v=solve_lin(f,obs,W,Lv[:,None],m,prec(b,pr.Ci,pr.k),c,iters=10,anneal=(100.,30.,10.,3.,1.),D=D,sc=sc);mr,br=apply_refiner(ref,Yv,u,v,m,b,c);A['joint']=x1;A['refined']=torch.exp(mr)-c
    e={k:float(nmae(x[:,:T],tv).mean()) for k,x in A.items()};print('%-22s cost %.4f best attack %.4f'%(tag,cost,min(e.values())),{k:round(a,3) for k,a in e.items()},'bits/day %.1f'%bits.mean() if bits is not None else '','%.0fs'%(time.time()-t),flush=True)
if __name__=='__main__':
    for p in (.002,.004,.008,.001): test('bits %g'%p,BitMeter(p))
    for th in (.1,.3): M=UsefulFill(th);M.noise=False;test('useful0 %g'%th,M)
    test('bits2 .002',BitMeter(.002,shapes=2));test('bits2 .004',BitMeter(.004,shapes=2));test('bits4 .001',BitMeter(.001,shapes=4))
