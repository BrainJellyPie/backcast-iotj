from core import *
T=168+27*24;q=.01/12**.5;D=28
xs,ys,A,xv,y,V,cs,cv,ms,mv=torch.load('t2.pt',weights_only=False);Pc,mb,sdh=torch.load('prior_c.pt')
name=sys.argv[1];f=Public(name)
x=xv[:64,:168]
def jacb(f,x):
    z=x.detach().requires_grad_(True);o=f(z).flatten(1);n=o.shape[1];I=torch.eye(n)[:,None].expand(n,len(z),n);return torch.autograd.grad(o,z,I,is_grads_batched=True)[0].transpose(0,1)
t=time.time();_,J1=jac(f,x);print('loop',time.time()-t,flush=True)
try: t=time.time();J2=jacb(f,x);print('batched',time.time()-t,(J1-J2).abs().max().item(),flush=True)
except Exception as e: print('batched fail',repr(e)[:200])
try:
    t=time.time()
    with torch.autocast('cpu',dtype=torch.bfloat16): _,J3=jac(f,x)
    print('bf16',time.time()-t,'rel err',((J1-J3).norm()/J1.norm()).item(),flush=True)
except Exception as e: print('bf16 fail',repr(e)[:200])
n=8;xx=xv[:n];y=release(f,xx,D);sc=y.mean((1,2,3))[:,None].clamp(min=.02);c=.05*sc;m=torch.log(y[:,:,0].mean(1).repeat(1,T//24).clamp(min=.01)+c)+mb.repeat(T//24);P=Pc.expand(n,T,T)
print('next-day read',nmae(torch.cat([y[:,:1,0].expand(-1,6,-1).reshape(n,-1),y[:,:,0].reshape(n,-1)],1),xx).mean())
t=time.time();a,u,v=smooth(f,y,m,P,c,q,iters=14,jac_at=range(14),anneal=(100.,30.,10.,3.,1.),verbose=1);print(name,'NMAE %.4f'%nmae(a,xx).mean(),'z-sd %.2f'%((torch.log(xx+c)-u)/v.sqrt()).std().item(),'%.0fs'%(time.time()-t))
print(scores(a,xx))
