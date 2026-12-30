"""mechanism data: error by day position with and without the overlap; singular spectrum of the whitened release system for every forecaster"""
from common import *
op,sh,va,vi=split('lcl',0);D,q=28,.01;OUT={}
f=make('dlinear',op,0);T=816;xv=fixed(vi,100,T);y=release(f,xv,D,q);xs=draw(sh,400,T,10);pr=Prior(release(f,xs,D,q),xs);ref=build_refiner('lcl',0,False);u,v,m,b,c=stage1(f,y,pr,T,q);N=torch.zeros(100,T);Dn=torch.zeros(100,T);st=[24*d for d in range(D)];Cw=torch.linalg.inv(pr.C[:168,:168])
for d,a in enumerate(st): _,uw,vw=solve(f,y[:,d:d+1],m[:,a:a+168],b[:,a:a+168],Cw,c,q,pr.k,it=8);N[:,a:a+168]+=uw/vw;Dn[:,a:a+168]+=1/vw
e=lambda x:((x.clamp(min=0)-xv).abs()/xv.mean(1,keepdim=True)).reshape(100,-1,24).mean((0,2)).numpy();mr,br=apply_refiner(ref,y,u,v,m,b,c);x3=torch.exp(solve(f,y,mr,br,torch.eye(T),c,q,1.,it=6,u0=mr,anneal=(3.,1.))[1])-c
OUT['day']=dict(joint=e(torch.exp(u)-c),single=e(torch.exp(N/Dn)-c),full=e(x3));print({k:v_.round(3)[[0,3,10,20,33]] for k,v_ in OUT['day'].items()},flush=True)
for name in ('dlinear','mlp','patchtst','ttm','bolt'):
    f=make(name,op,0);T=nhours(f,D);k=6;x=fixed(vi,k,T);y=release(f,x,D,q);xs=draw(sh,200,T,10);pr=Prior(release(f,xs,D,q),xs);m,b,c=pr(y,T);w,st=windows(x,f,D);_,J=jac(f,w.reshape(-1,f.L));J=J.reshape(k,D,24,f.L);S=[]
    for i in range(k):
        A=torch.zeros(D*24,T)
        for d,a in enumerate(st): A[d*24:d*24+24,a:a+f.L]=J[i,d]
        A=A*(x[i]+c[i])/QS(q);L=pr.L*(b[i]*pr.k)[:,None];s=torch.linalg.svdvals(A@L);S.append(s.numpy())
    S=np.stack(S);OUT[name]=dict(s=S,T=T);print(name,'share of directions above noise',((S>1).sum(1)/T).round(3),'resolved',((S**2/(1+S**2)).sum(1)/T).round(3),flush=True)
pickle.dump(OUT,open('res/why.pkl','wb'))
