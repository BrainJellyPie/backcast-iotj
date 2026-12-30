from defend import *
op,sh,va,vi=split('lcl',0);f=make('dlinear',op,0);D=28;Tl=816+24;act_=lambda x,L:torch.stack([x[:,168+24*d:192+24*d] for d in range(D)],1)/L[:,None,None]
def prep(h,n,s): x=draw(h,n,Tl,s);L=x[:,:168].mean(1).clamp(min=.05);return release(f,x[:,:-24],D,0)[:,:,0]/L[:,None,None],act_(x,L)
S,A=prep(op,700,5);Sv,Av=prep(va,400,6);nm=lambda z:((z.clamp(min=0)-Av).abs().mean((1,2))/Av.mean((1,2))).mean().item();g=torch.Generator().manual_seed(0);print('plain',nm(Sv))
for th in ():
    M=UsefulFill(th).fit(S,A);W=WaterFill(th).fit(S);print(th,'useful %.4f bits %.1f kept %d'%(nm(M.release(Sv,g)),M.bits,int((M.kap>0).sum())),'| plain wf %.4f bits %.1f'%(nm(W.release(Sv,g)),W.bits),'noise-free useful %.4f'%nm(M.useful(Sv)),'w',M.wk.numpy().round(2) if th==.0003 else '',flush=True)
for M in (Hold(4),Hold(7),Codebook(256),LowRank(6),MA(28)): M.fit(S);print(type(M).__name__,nm(M.release(Sv,g)))
print('--- bit meter')
for lam in (.00005,.0002,.0005,.001,.002,.004,.008,.016):
    t=time.time();M=BitMeter(lam).fit(S,A);z=M.release(Sv,g);print(lam,'cost %.4f'%nm(z),'bits/day %.1f (after week 1: %.1f) atoms/day %.2f, total bits per home %.0f'%(M.last_bits.mean(),M.last_bits[:,7:].mean(),M.last_nat.mean(),M.last_bits.sum(1).mean()),'a',M.a.numpy().round(2),'%.0fs'%(time.time()-t),flush=True)
