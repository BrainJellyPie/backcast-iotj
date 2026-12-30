from t_def3 import *
nm=lambda z:((z.clamp(min=0)-act/Lv[:,None,None]).abs().mean((1,2))/(act/Lv[:,None,None]).mean((1,2))).mean().item();y=yv/Lv[:,None,None];print('plain %.4f'%nm(y));t=time.time()
yb=ys/Ls[:,None,None];ab_=act_(xs)/Ls[:,None,None];nb=lambda z:((z.clamp(min=0)-ab_).abs().mean((1,2))/ab_.mean((1,2))).mean().item();print('plain (1500 shadow) %.4f'%nb(yb),'hold7 %.4f'%nb(Hold(7).release(yb,None)),'hold4 %.4f'%nb(Hold(4).release(yb,None)),'low6 %.4f'%nb(LowRank(6).fit(S).release(yb,None)),'code256 %.4f'%nb(Codebook(256).fit(S).release(yb,None)))
for w in (1,2,4,7,14,28):
    print('w',w,[(r,round(r/w,2),round(nb(FewNumbers(r,w).fit(S,Ao).release(yb,None)),4)) for r in (1,2,4,8,16,24)],'%.0fs'%(time.time()-t),flush=True)
