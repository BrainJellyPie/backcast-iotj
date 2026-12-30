from common import *
name,n=sys.argv[1],int(sys.argv[2]);D,q=28,.01;op,sh,va,vi=split('lcl',0);f=make(name,op,0);T=nhours(f,D);xv=fixed(va,n,T);y=release(f,xv,D,q);xs=draw(sh,250,T,10);pr=Prior(release(f,xs,D,q),xs);ref=build_refiner('lcl',0,False);E=lambda x:nmae(x[:,-816:],xv[:,-816:]).mean();t=time.time()
for r in ((0,2) if name!='dlinear' else (0,2)):
    o=backcast(f,y,pr,ref,T,q,restarts=r);z=lambda u,v:((torch.log(xv+o['c'])-u)/v.sqrt())[:,-816:].std().item();print(name,'restarts',r,'x1 %.4f x2 %.4f x3 %.4f'%tuple(E(o[k]) for k in('x1','x2','x3')),'z %.2f %.2f %.2f'%(z(o['u1'],o['v1']),z(o['mr'],o['br']**2),z(o['u3'],o['v3'])),'avg x2x3 %.4f'%E((o['x2']+o['x3'])/2),'%.0fs'%(time.time()-t),flush=True)
