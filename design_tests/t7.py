from core import *
kind=sys.argv[1];o=torch.load(f't6_{kind}.pt');torch.manual_seed(0);T=816
Pc,mb,sdh=torch.load('prior_c.pt')
def feat(z,full=True):
    x,y,m,c,sc,a,u,v=z;B=len(x);ls=torch.log(sc);D=y.shape[1];p=torch.log(y[:,:,0].clamp(min=0)+c[:,:,None])-ls[:,:,None]            # B,D,24
    lag=[]
    for l in range(1,8):
        idx=(torch.arange(D+6)+l-7).clamp(0,D-1);lag.append(p[:,idx].reshape(B,-1))
    own=p[:,(torch.arange(D+6)-7).clamp(0,D-1)].reshape(B,-1);hr=torch.arange(T)/24*2*math.pi
    ch=[u-ls,.5*torch.log(v)+2,m-ls,own]+lag+[torch.sin(hr).expand(B,T),torch.cos(hr).expand(B,T),(torch.arange(T)/T).expand(B,T)]
    return torch.stack(ch,1)
class UNet(nn.Module):
    def __init__(s,ci,W=48,co=2):
        super().__init__();s.i=nn.Conv1d(ci,W,5,padding=2);s.b=nn.ModuleList();s.dil=(1,2,4,24,48,1,3,24,72,1)
        for k in s.dil: s.b.append(nn.ModuleList([nn.GroupNorm(4,W),nn.Conv1d(W,2*W,3,padding=k,dilation=k),nn.Conv1d(W,W,1)]))
        s.o=nn.Conv1d(W,co,1);nn.init.zeros_(s.o.weight);nn.init.zeros_(s.o.bias)
    def forward(s,x):
        h=s.i(x)
        for n,c,p in s.b: a,b=c(n(h)).chunk(2,1);h=h+p(torch.tanh(a)*torch.sigmoid(b))
        return s.o(h)
tr,va=o['s'],o['v'];X,V=feat(tr),feat(va);ut=torch.log(tr[0]+tr[3]);uv=torch.log(va[0]+va[3]);ntr=len(X)
net=UNet(X.shape[1]);steps=int(sys.argv[2]);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,4e-3,total_steps=steps);t=time.time()
for it in range(steps):
    i=torch.randint(0,ntr,(16,));s0=int(torch.randint(0,34-14,(1,)))*24;w=slice(s0,s0+14*24)
    o_=net(X[i][:,:,w]);sd=tr[7][i][:,w].sqrt();mu=tr[6][i][:,w]+sd*o_[:,0];xh=torch.exp(mu)-tr[3][i];lb=o_[:,1]+torch.log(sd);e=(mu-ut[i][:,w]).abs()
    l=((xh-tr[0][i][:,w]).abs().mean(1)/tr[4][i][:,0]).mean()+.1*(e.detach()/lb.exp()+lb).mean();opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
    if it%200==199 or it==steps-1:
        with torch.no_grad(): o_=net.eval()(V);sd=va[7].sqrt();mu=va[6]+sd*o_[:,0];net.train()
        print(kind,it+1,'val start %.4f refined %.4f'%(nmae(va[5],va[0]).mean(),nmae(torch.exp(mu)-va[3],va[0]).mean()),'%.0fs'%(time.time()-t),flush=True)
torch.save((net.state_dict(),mu,o_[:,1]+torch.log(sd)),f't7_{kind}.pt')
