"""usage: run_main.py dataset seed forecaster [ours|base|both|rest] [baseline subset: all|core]"""
from common import *
ds,seed,name,part=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4];sub=sys.argv[5] if len(sys.argv)>5 else 'all'
D,q=28,.01;R=816;op,sh,va,vi=split(ds,seed);f=make(name,op,seed);T=nhours(f,D);nd=T//24;pub=isinstance(f,Public)
NV=({'ttm':60 if seed==0 else 40,'bolt':32 if seed==0 else 20,'chronos2':12} if ds=='lcl' else {'ttm':24,'bolt':12}).get(name,100);NV=min(NV,len(vi));NS={'bolt':2500,'chronos2':1200}.get(name,3500);NW={'bolt':10,'ttm':16,'chronos2':6}.get(name,40)
xv,xa=fixed(vi,NV,T),fixed(va,NW,T);t0=time.time();yv,ya=release(f,xv,D,q),release(f,xa,D,q);OUT={};log=lambda *a:print(ds,seed,name,*a,'| %.0fs'%(time.time()-t0),flush=True)
def rep(n,x): e,c,k=scores(x[:,-R:],xv[:,-R:]);OUT[n]=dict(nmae=e,corr=c,peak=k,rec=x[:,-R:].clamp(min=0).numpy().astype(np.float32) if n in KEEP else None);log('%-24s NMAE %.4f corr %.3f peak %.3f'%(n,e.mean(),c.mean(),k.mean()))
KEEP=('BackCast','Next-day forecast','Joint smoothing only','Transformer','DPS','Per-window + learned start')
fn=f'res/main_{ds}_{seed}_{name}_{part}.pkl'
if part in('ours','both'):
    n=400 if not pub else 250;xs=draw(sh,n,T,10+seed);ys=release(f,xs,D,q);pr=Prior(ys,xs);ref=build_refiner(ds,seed,False);
    RS={'bolt':2,'chronos2':2}.get(name,0);OUT['_restarts']=RS                 # chosen on validation homes by reconstruction error (dev.py), see DESIGN_FREEZE.md
    o=backcast(f,yv,pr,ref,T,q,restarts=RS)
    rep('Joint smoothing only',o['x1']);rep('+ refiner',o['x2']);rep('BackCast',o['x3']);OUT['_post']={k:o[k][:,-R:].numpy().astype(np.float32) for k in('u1','v1','mr','br','u3','v3')};OUT['_c']=o['c'].numpy()
if part in('base','both'):
    xs=draw(sh,NS,T,10+seed);ys=release(f,xs,D,q);log('shadow releases')
    for k,v in day_reads(yv,nd).items(): rep(k,v)
    rep('Ridge',ridge(ys,xs,yv));kinds=('MLP','GRU','TCN','iTransformer','Transformer','ModernTCN') if sub=='all' else ('TCN','Transformer','ModernTCN')
    for k in kinds:
        n=fit_net(k,ys,xs,steps=800,seed=seed);m,b=use_net(n,yv,nd);rep(k,m)
        if k=='Transformer': G=(m,b)
    if sub=='all':
        n=fit_eps(xs,600,seed,cond=(cond_ch(ys,nd),torch.log(xs/level(ys)+.05)));rep('CSDI',csdi(n,yv,nd,S=16,k=7,seed=seed))
    st=150 if pub else 300;W=20 if not pub else 10;gs=seed if ds=='lcl' else 0;p=f'ckpt/gen_{ds}_{gs}_{f.L}.pt'
    if os.path.exists(p): z=torch.load(p,weights_only=False);vae,eps=z
    else: xg=draw(split(ds,gs)[1],4000,T,50+gs);vae=fit_vae(xg,f.L,2500,gs);eps=fit_eps(xg,900,gs);torch.save((vae,eps),p)
    rep('Per-window (DLG)',per_window(f,yv,T,q,steps=st,bs=W));rep('GMI',per_window(f,yv,T,q,vae=vae,lr=.08,steps=st,bs=W));rep('Per-window + learned start',per_window(f,yv,T,q,G[0],steps=st,bs=W));rep('TS-Inverse',per_window(f,yv,T,q,G[0],G[1],steps=st,bs=W))
    zs=(.1,.2,.4,.7) if not pub else (.2,.5);
    if sub=='core': zs=(pickle.load(open(f'res/main_lcl_0_{name}_base.pkl','rb'))['_zeta'],)                     # step size chosen once, on London validation homes of split 0
    e={z:nmae(dps(eps,f,ya,T,q,S=60 if pub else 100,zeta=z,bs=W)[:,-R:],xa[:,-R:]).mean() for z in zs};z=min(e,key=e.get);OUT['_zeta']=z;log('DPS validation',{a:round(float(b),3) for a,b in e.items()});rep('DPS',dps(eps,f,yv,T,q,S=60 if pub else 100,zeta=z,bs=W,seed=seed))
if part=='rest':                                                              # the four attacks that the shorter list leaves out
    xs=draw(sh,NS,T,10+seed);ys=release(f,xs,D,q);log('shadow releases')
    for k in('MLP','GRU','iTransformer'): m,b=use_net(fit_net(k,ys,xs,steps=800,seed=seed),yv,nd);rep(k,m)
    n=fit_eps(xs,600,seed,cond=(cond_ch(ys,nd),torch.log(xs/level(ys)+.05)));rep('CSDI',csdi(n,yv,nd,S=16,k=7,seed=seed))
OUT['_truth']=xv[:,-R:].numpy();OUT['_pub']=yv.numpy();OUT['_time']=time.time()-t0;pickle.dump(OUT,open(fn,'wb'));log('saved')
