"""one London test home, the same 34 days, recovered from the releases of five forecasters (for the illustration)"""
from common import *
op,sh,va,vi=split('lcl',0);ref=build_refiner('lcl',0,False);D,q=28,.01;k=int(sys.argv[1]);days0=int(sys.argv[2]);out={};R=816
end=days0*24+1176                                                           # common last hour for every forecaster
for name in ('dlinear','mlp','patchtst','ttm','bolt'):
    f=make(name,op,0);T=nhours(f,D);x=torch.tensor(vi[k][end-T:end])[None];y=release(f,x,D,q);xs=draw(sh,250,T,10);pr=Prior(release(f,xs,D,q),xs);o=backcast(f,y,pr,ref,T,q,restarts=2 if name=='bolt' else 0)
    out[name]=dict(x=x[0,-R:].numpy(),pub=y[0,:,0].numpy(),x3=o['x3'][0,-R:].numpy(),mr=o['mr'][0,-R:].numpy(),br=o['br'][0,-R:].numpy(),c=float(o['c']));print(name,nmae(o['x3'][:,-R:],x[:,-R:]),flush=True)
pickle.dump(out,open(f'res/demo_{k}.pkl','wb'))
