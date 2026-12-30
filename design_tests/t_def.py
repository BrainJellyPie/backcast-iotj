from defend import *
ds,seed='lcl',0;D,q,B0=28,.01,14;op,sh,va,vi=split(ds,seed);f=make('dlinear',op,0);T=168+24*(D-1);Tl=T+24*B0+24          # burn-in days before the recorded releases, one day after for scoring the forecast
X=draw(op,900,Tl,5);w=X[:,:-24];Y=release(f,w,D+B0,q);lev=X[:,:168].mean(1).clamp(min=.05);S=Y[:,:,0]/lev[:,None,None]
act=torch.stack([X[:,168+24*d:192+24*d] for d in range(D+B0)],1)/lev[:,None,None];print('forecast NMAE',((S-act).abs().mean((1,2))/act.mean((1,2))).mean().item(),'var of S within home',(S-S.mean(1,keepdim=True)).var().item())
nm=lambda z:((z-act).abs().mean((1,2))/act.mean((1,2))).mean().item();g=torch.Generator().manual_seed(0)
for M in [WaterFill(t) for t in (.002,.005,.01,.02,.05,.1,.2,.4)]:
    M.fit(S);z=M.release(S,g);print(type(M).__name__,'dist rms %.3f'%(z-S).pow(2).mean().sqrt().item(),'forecast NMAE %.4f'%nm(z),'bits/day %.1f'%M.bits if hasattr(M,'bits') else '',flush=True)
    print('   a',M.a.numpy().round(2),'kept',int((M.kap>0).sum()),'trace',np.round(M.trace,3)[-4:])
