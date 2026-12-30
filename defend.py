"""Release mechanisms (all causal, applied on the device) and the attack that knows them."""
from common import *
Hd=24
# ------------------------------------------------------------------ linear-Gaussian attack: W vec(yhat/lev) + unit noise = obs
def solve_lin(f,obs,W,lev,m,P,c,iters=10,anneal=(30.,10.,3.,1.),u0=None,D=28,bs=50,sc=None):
    sc=torch.ones(len(obs),1) if sc is None else sc;k=W.shape[0]//D;w=W[:k,:Hd]
    blk=w if W.shape[0]%D==0 and torch.allclose(W,kron_d(w,D)) else None                # same transform for every day: use the window structure, about ten times faster
    out=[]
    for a in range(0,len(obs),bs): s=slice(a,a+bs);out.append(_sl(f,obs[s],W,lev[s],m[s],P[s] if P.ndim==3 and len(P)==len(obs) else P,c[s],iters,anneal,None if u0 is None else u0[s],D,sc[s],blk))
    return [torch.cat(z) for z in zip(*out)]
def _sl(f,obs,W,lev,m,P,c,iters,anneal,u0,D,sc,blk=None):
    B,T=m.shape;u=(m if u0 is None else u0).clone();mu=torch.full((B,),1e-3);X=lambda u:torch.exp(u)-c;P=P.expand(B,T,T)
    def resid(u): w,st=windows(X(u),f,D);v=fwd(f,w.reshape(-1,f.L)).reshape(B,-1)/lev;return (obs-v@W.T)*sc,st
    r,st=resid(u);obj=lambda r,u,h:(r**2).sum(1)/h**2+((u-m)*(P@(u-m)[...,None])[...,0]).sum(1)
    for it in range(iters):
        h=anneal[min(it,len(anneal)-1)];w,_=windows(X(u),f,D);_,J=jac(f,w.reshape(-1,f.L));J=J.reshape(B,D,Hd,f.L);e=torch.exp(u)/lev*sc
        if blk is not None:
            Jw=torch.einsum('kh,bdhl->bdkl',blk,J);Bk=Jw.transpose(2,3)@Jw;G=torch.zeros(B,T,T);b=torch.zeros(B,T);vb=torch.einsum('bdkl,bdk->bdl',Jw,r.reshape(B,D,-1))
            for d,a in enumerate(st): G[:,a:a+f.L,a:a+f.L]+=Bk[:,d];b[:,a:a+f.L]+=vb[:,d]
            G=G*e[:,:,None]*e[:,None,:];b=b*e
        else:
            JF=torch.zeros(B,D*Hd,T)
            for d,a in enumerate(st): JF[:,d*Hd:d*Hd+Hd,a:a+f.L]=J[:,d]
            A=torch.einsum('mk,bkt->bmt',W,JF)*e[:,None];G=A.transpose(1,2)@A;b=torch.einsum('bmt,bm->bt',A,r)
        o0=obj(r,u,h);rhs=b/h**2-(P@(u-m)[...,None])[...,0];K=G/h**2+P
        for tr in range(3):
            C=torch.linalg.cholesky(K+torch.diag_embed(torch.diagonal(K,dim1=1,dim2=2)*mu[:,None]));s=torch.cholesky_solve(rhs[...,None],C)[...,0].clamp(-2,2);un=torch.maximum(u+s,torch.log(c*1.02));rn,_=resid(un);on=obj(rn,un,h);ok=on<o0;u=torch.where(ok[:,None],un,u);r=torch.where(ok[:,None],rn,r);mu=torch.where(ok,mu*.3,mu*10).clamp(1e-6,1e3)
            if ok.float().mean()>.7: break
            o0=torch.where(ok,on,o0);rhs=torch.where(ok[:,None],torch.zeros_like(rhs),rhs)
    C=torch.linalg.cholesky(G+P);return X(u),u,torch.diagonal(torch.cholesky_inverse(C),dim1=1,dim2=2)
def kron_d(A,D): return torch.block_diag(*[A]*D)
def whiten(S): w,U=torch.linalg.eigh(S);return (U/w.clamp(min=1e-10).sqrt())@U.T
RV=lambda q:q**2/12
# ------------------------------------------------------------------ mechanisms: fit(population releases s=y/lev) ; release(s,gen) -> z ; attack view (obs,W)
class Mech:
    pure=False                                                                # pure: rounding of the published value is the only noise
    def fit(s,S): return s
class Identity(Mech):
    pure=True
    def release(s,y,g): return y
    def view(s,z,D,rv): return z.flatten(1)/rv**.5,torch.eye(D*Hd)/rv**.5
class White(Mech):
    def __init__(s,a,kind='gauss'): s.a=a;s.k=kind
    def release(s,y,g):
        if s.k=='gauss': return y+s.a*torch.randn(y.shape,generator=g)
        u=torch.rand(y.shape,generator=g)-.5;return y-s.a/2**.5*u.sign()*torch.log1p(-2*u.abs().clamp(max=.4999999))          # Laplace with sd a
    def view(s,z,D,rv): v=(s.a**2+rv)**.5;return z.flatten(1)/v,torch.eye(D*Hd)/v
class Round(Mech):
    def __init__(s,a): s.a=a
    def release(s,y,g): return torch.round(y/s.a)*s.a
    def view(s,z,D,rv): v=(s.a**2/12+rv)**.5;return z.flatten(1)/v,torch.eye(D*Hd)/v
class AR(Mech):                                                              # noise that repeats from day to day, so overlaps cannot average it out
    def __init__(s,a,rho=.9): s.a=a;s.rho=rho
    def release(s,y,g):
        e=torch.randn(y.shape,generator=g);n=e.clone()
        for d in range(1,y.shape[1]): n[:,d]=s.rho*n[:,d-1]+(1-s.rho**2)**.5*e[:,d]
        return y+s.a*n
    def view(s,z,D,rv): t=torch.arange(D).float();R=torch.kron(s.a**2*s.rho**(t[:,None]-t[None]).abs(),torch.eye(Hd))+rv*torch.eye(D*Hd);W=whiten(R);return z.flatten(1)@W.T,W
class Fourier(Mech):                                                         # Fourier perturbation: keep k low frequencies, noise on them
    def __init__(s,a,k=4):
        t=torch.arange(Hd)/Hd*2*math.pi;B=[torch.ones(Hd)/Hd**.5]
        for j in range(1,k+1): B+=[torch.cos(j*t)*(2/Hd)**.5,torch.sin(j*t)*(2/Hd)**.5]
        s.B=torch.stack(B);s.a=a
    def release(s,y,g): c=y@s.B.T;u=torch.rand(c.shape,generator=g)-.5;c=c-s.a/2**.5*u.sign()*torch.log1p(-2*u.abs().clamp(max=.4999999));return c@s.B
    def view(s,z,D,rv): v=(s.a**2+rv)**.5;return (z@s.B.T).flatten(1)/v,kron_d(s.B,D)/v
class MA(Mech):                                                              # moving average over the last w releases
    pure=True
    def __init__(s,w): s.w=w
    def M(s,D): A=torch.zeros(D,D);[A.__setitem__((d,slice(max(0,d-s.w+1),d+1)),1/min(d+1,s.w)) for d in range(D)];return A
    def release(s,y,g): return torch.einsum('de,beh->bdh',s.M(y.shape[1]),y)
    def view(s,z,D,rv): return z.flatten(1)/rv**.5,torch.kron(s.M(D),torch.eye(Hd))/rv**.5
class Hold(MA):                                                              # one profile per block of w days
    def M(s,D): A=torch.zeros(D,D);[A.__setitem__((d,d//s.w*s.w),1) for d in range(D)];return A
class LowRank(Mech):
    pure=True
    def __init__(s,k): s.k=k
    def fit(s,S): X=S.reshape(-1,Hd);s.mu=X.mean(0);w,U=torch.linalg.eigh(torch.cov((X-s.mu).T));s.U=U[:,-s.k:];return s
    def release(s,y,g): return s.mu+(y-s.mu)@s.U@s.U.T
    def view(s,z,D,rv): return ((z-s.mu)@s.U+s.mu@s.U).flatten(1)/rv**.5,kron_d(s.U.T,D)/rv**.5
class Codebook(Mech):
    def __init__(s,k): s.k=k
    def fit(s,S): from sklearn.cluster import MiniBatchKMeans;X=S.reshape(-1,Hd);m=MiniBatchKMeans(s.k,n_init=3,random_state=0,batch_size=4096).fit(X.numpy());s.C=torch.tensor(m.cluster_centers_,dtype=torch.float32);z=s.release(X[None],None)[0];s.R=torch.cov((X-z).T)+1e-6*torch.eye(Hd);return s
    def release(s,y,g): i=torch.cdist(y.reshape(-1,Hd),s.C).argmin(1);return s.C[i].reshape(y.shape)
    def view(s,z,D,rv): W=kron_d(whiten(s.R+rv*torch.eye(Hd)),D);return z.flatten(1)@W.T,W
class InputNoise(Mech):                                                      # local perturbation of every reading once, forecast computed afterwards (handled by the caller)
    pure=True
    def __init__(s,a): s.a=a
    view=Identity.view
class WaterFill(Mech):
    """causal rate-distortion release: predict today's forecast from what is already public, pass only the surprise through the Gaussian test channel"""
    def __init__(s,theta,lags=7,noise=True): s.th=theta;s.l=lags;s.noise=noise
    def pred(s,z,d): r=s.b.expand(len(z),Hd).clone();[r.add_(s.a[k-1]*(z[:,d-k] if d>=k else s.mu)) for k in range(1,s.l+1)];return r            # non-negative lag weights with sum below one: always stable
    def run(s,y,g):
        z=torch.zeros_like(y);E=[]
        for d in range(y.shape[1]):
            r=s.pred(z,d);e=y[:,d]-r;E.append(e);n=torch.randn(e.shape,generator=g) if s.noise else torch.zeros_like(e);z[:,d]=r+((e@s.U)*s.kap+n*(s.th*s.kap).sqrt())@s.U.T
        return z,torch.stack(E,1)
    def fit(s,S):
        from scipy.optimize import nnls
        g=torch.Generator().manual_seed(1);s.mu=S.reshape(-1,Hd).mean(0);z=S;s.U=torch.eye(Hd);s.kap=torch.ones(Hd);tr=[]
        for it in range(10):
            A=torch.stack([torch.cat([(z[:,d-k] if d>=k else s.mu.expand(len(z),Hd))-s.mu for d in range(s.l,S.shape[1])]).flatten() for k in range(1,s.l+1)],1).double().numpy();Y=torch.cat([S[:,d]-s.mu for d in range(s.l,S.shape[1])]).flatten().double().numpy()
            a=nnls(A.T@A,A.T@Y)[0];a=a*min(1,.98/max(a.sum(),1e-9));s.a=torch.tensor(a,dtype=torch.float32);s.b=s.mu*(1-s.a.sum())
            z,E=s.run(S,g);E=E[:,s.l:].reshape(-1,Hd);w,U=torch.linalg.eigh(E.T@E/len(E));s.U=U;s.lam=w;s.kap=(1-s.th/w.clamp(min=1e-9)).clamp(min=0);tr.append(float(w.sum()))
        s.trace=tr;s.bits=float((.5*torch.log2((s.lam/s.th).clamp(min=1))).sum());return s
    def release(s,y,g): return s.run(y,g)[0]
    def view(s,z,D,rv):
        k=s.kap>1e-6;U,kap=s.U[:,k],s.kap[k];sd=((s.th*kap if s.noise else 0*kap)+rv).sqrt();o=[]
        for d in range(D): r=s.pred(z,d);o.append((((z[:,d]-r)@U)+(r@U)*kap)/sd)
        return torch.cat(o,1),kron_d((U*(kap/sd)).T,D)
class UsefulFill(WaterFill):
    """guarded release: (1) keep only the part of the forecast stream that predicts the actual load, m_d = sum_k w_k * (past forecast averages) ; (2) send the surprise of m_d through the Gaussian test channel"""
    def feats(s,y):                                                          # causal averages of the forecast stream: today, last 3, last 7, last 14, all so far, same weekday
        D=y.shape[1];Ms=[]
        for w in (1,3,7,14,99):
            A=torch.zeros(D,D);[A.__setitem__((d,slice(max(0,d-w+1),d+1)),1/min(d+1,w)) for d in range(D)];Ms.append(A)
        A=torch.zeros(D,D);[A.__setitem__((d,d-7 if d>=7 else d),1.) for d in range(D)];Ms.append(A);return torch.stack(Ms)
    def fit(s,S,act=None):
        Mb=s.feats(S);F_=torch.einsum('kde,neh->kndh',Mb,S);X=torch.cat([F_.permute(1,2,3,0),torch.zeros(*S.shape,0)],-1);hb=torch.eye(Hd).expand(*S.shape,Hd);A=torch.cat([X,hb],-1).reshape(-1,X.shape[-1]+Hd).double();t=act.reshape(-1).double();w=torch.ones(len(t),dtype=torch.double)
        for _ in range(15): Aw=A*w[:,None];be=torch.linalg.solve(Aw.T@A+1e-3*len(t)*torch.diag(torch.cat([torch.ones(6),torch.zeros(Hd)]).double()*1e-1),Aw.T@t);w=1/(t-A@be).abs().clamp(min=.05)       # least absolute deviations
        s.wk=be[:6].float();s.bh=be[6:].float();s.Mt=torch.einsum('k,kde->de',s.wk,Mb);m=s.useful(S);return super().fit(m)
    def useful(s,y): D=y.shape[1];Mt=torch.einsum('k,kde->de',s.wk,s.feats(y));return torch.einsum('de,neh->ndh',Mt,y)+s.bh
    def release(s,y,g): return s.run(s.useful(y),g)[0]
    def view(s,z,D,rv):
        k=s.kap>1e-6;U,kap=s.U[:,k],s.kap[k];sd=(s.th*kap+rv).sqrt();w=(U*(kap/sd)).T;o=[]
        for d in range(D): r=s.pred(z,d);o.append((((z[:,d]-r)@U)+(r@U)*kap)/sd-w@s.bh)
        return torch.cat(o,1),torch.kron(s.Mt[:D,:D].contiguous(),w.contiguous())
class BitMeter(UsefulFill):
    """bit-metered release. The device predicts today's profile from what is already public and spells the surprise with atoms, coarse first, from public dictionaries.
    Every symbol has a public code length; an atom is sent only if it lowers the release error by more than `price` per bit. The total code length bounds the information about the history, whatever the attack."""
    pure=False
    def __init__(s,price,K=512,nmax=6,rounds=6,shapes=1): s.price=price;s.K=K;s.sh=shapes;s.nmax=nmax;s.R=rounds;s.l=7;s.noise=False
    def code(s,m,learn=False):
        N,D=m.shape[:2];z=torch.zeros_like(m);bits=torch.zeros(N,D);nat=torch.zeros(N,D);acc=torch.zeros(s.K,Hd);cnt=torch.zeros(s.nmax,s.K);st=torch.zeros(s.nmax);go=torch.zeros(s.nmax);lk=-torch.log2(s.p);s.idx=torch.full((N,D,s.nmax),-1)
        for d in range(D):
            e=m[:,d]-s.pred(z,d);on=torch.ones(N,dtype=torch.bool)
            for n in range(s.nmax):
                nxt=s.lst[n+1] if n+1<s.nmax else 0.;cost=(e[:,None]-s.C[None]).abs().mean(2)+s.price*(lk[n][None]+s.lgo[n]+nxt-s.lst[n]);v,k=cost.min(1);tk=on&(v<e.abs().mean(1));st[n]+=(on&~tk).sum();go[n]+=tk.sum()
                bits[:,d]+=torch.where(on&~tk,s.lst[n],0.)+torch.where(tk,s.lgo[n]+lk[n][k],0.);nat[:,d]+=tk;on=tk;s.idx[tk,d,n]=k[tk]
                if not tk.any(): break
                if learn: acc.index_add_(0,k[tk],e[tk]);cnt[n].index_add_(0,k[tk],torch.ones(int(tk.sum())))
                e=torch.where(tk[:,None],e-s.C[k],e)
            z[:,d]=m[:,d]-e
        if learn: s.acc,s.cnt,s.sst,s.sgo=acc,cnt,st,go
        return z,bits,nat
    def fit(s,S,act=None):
        from sklearn.cluster import MiniBatchKMeans
        from scipy.optimize import nnls
        s.th=.02;UsefulFill.fit(s,S,act);m=s.useful(S);s.mu=m.reshape(-1,Hd).mean(0);z,E=s.run(m,torch.Generator().manual_seed(1));X=E.reshape(-1,Hd).numpy();C=[]                                            # one dictionary for all scales: successive residuals give coarse to fine shapes
        for n in range(s.sh): km=MiniBatchKMeans(s.K//s.sh,n_init=1,random_state=n,batch_size=4096,max_iter=30).fit(X);C.append(torch.tensor(km.cluster_centers_,dtype=torch.float32));X=X-km.cluster_centers_[km.labels_]
        s.C=torch.cat(C);s.p=torch.full((s.nmax,s.K),1/s.K);s.lst=torch.full((s.nmax,),1.);s.lgo=torch.full((s.nmax,),1.)
        for it in range(s.R):
            z,_,_=s.code(m,True);g_=s.cnt.sum(0)+.1;g_=g_/g_.sum();s.p=(s.cnt+60*g_)/(s.cnt.sum(1,keepdim=True)+60);ps=(s.sst+1)/(s.sst+s.sgo+2);s.lst=-torch.log2(ps);s.lgo=-torch.log2(1-ps);c_=s.cnt.sum(0);h=c_>3;s.C[h]=.3*s.C[h]+.7*(s.acc[h]/c_[h][:,None])
            A=torch.stack([torch.cat([(z[:,d-k] if d>=k else s.mu.expand(len(z),Hd))-s.mu for d in range(1,S.shape[1])]).flatten() for k in range(1,s.l+1)],1).double().numpy();Y=torch.cat([m[:,d]-s.mu for d in range(1,S.shape[1])]).flatten().double().numpy();a=nnls(A.T@A,A.T@Y)[0];a=a*min(1,.99/max(a.sum(),1e-9));s.a=torch.tensor(a,dtype=torch.float32);s.b=s.mu*(1-s.a.sum())
        z,bits,nat=s.code(m);e=(m-z)[:,7:].reshape(-1,Hd);s.Rq=e.T@e/len(e)+1e-6*torch.eye(Hd);s.bits=float(bits.mean());return s
    def release(s,y,g): z,s.last_bits,s.last_nat=s.code(s.useful(y));return z
    def view(s,z,D,rv): w=whiten(s.Rq+rv*torch.eye(Hd));return (z@w.T-w@s.bh).flatten(1),torch.kron(s.Mt[:D,:D].contiguous(),w.contiguous())
class FewNumbers(Mech):
    """guarded release. Every w days the device sends r numbers: the r most useful coordinates of what its forecasts add to the public past.
    Receivers expand them with a public basis and hold the profile until the next refresh. r*ceil(D/w) numbers can resolve at most that many directions of the history, whatever the attack."""
    pure=True
    def __init__(s,r,w,it=5): s.r=r;s.w=w;s.it=it;s.k=r/w
    def ops(s,D):                                                            # causal views of the forecast stream at each refresh day: today, last week, all so far
        O=[]
        for d in range(0,D,s.w): a=torch.zeros(3,D);a[0,d]=1;a[1,max(0,d-6):d+1]=1/min(d+1,7);a[2,:d+1]=1/(d+1);O.append(a)
        return torch.stack(O)                                                # J,3,D
    def priv(s,y): return torch.einsum('jcd,ndh->njch',s.ops(y.shape[1]),y).flatten(2)       # N,J,72
    def roll(s,y):
        X=s.priv(y);N,J=X.shape[:2];z=torch.zeros(N,J,Hd);zp=s.mu.expand(N,Hd);nums=[]
        for j in range(J):
            i=min(j,1);pub=zp@s.Pz[i].T+s.pb[i];full=X[:,j]@s.Bx[i].T+zp@s.Bz[i].T+s.bb[i];a=(full-pub)@s.U[i];z[:,j]=pub+a@s.U[i].T;nums.append(a);zp=z[:,j]
        s.nums=torch.stack(nums,1);return z
    def fit(s,S,act=None):
        N,D=S.shape[:2];J=len(range(0,D,s.w));X=s.priv(S);s.mu=act.reshape(-1,Hd).median(0)[0];zp=torch.cat([s.mu.expand(N,1,Hd),X[:,:-1,48:]],1);blk=[(j*s.w,min(D,(j+1)*s.w)) for j in range(J)]
        def lad(F_,Y,lam):                                                    # least absolute deviations with ridge towards zero, one weight vector per output hour
            A=torch.cat([F_,torch.ones(len(F_),1)],1).double();Y=Y.double();R_=lam*len(A)*torch.eye(A.shape[1],dtype=torch.double);R_[-1,-1]=1e-9;B_=torch.linalg.solve(A.T@A+R_,A.T@Y)
            for _ in range(6):
                w=1/(Y-A@B_).abs().clamp(min=.08)
                B_=torch.stack([torch.linalg.solve((A*w[:,h:h+1]).T@A+R_*float(w[:,h].mean()),(A*w[:,h:h+1]).T@Y[:,h]) for h in range(Hd)],1)
            return B_[:-1].T.float(),B_[-1].float()
        for t in range(s.it):
            s.Bx,s.Bz,s.bb,s.Pz,s.pb,s.U=[],[],[],[],[],[]
            for i,js in enumerate(([0],list(range(1,J)))):                    # the first release has no public past
                if not js: [q.append(q[0]) for q in (s.Bx,s.Bz,s.bb,s.Pz,s.pb,s.U)];continue
                Xs=torch.cat([X[:,j] for j in js for _ in range(*blk[j])]);Zs=torch.cat([zp[:,j] for j in js for _ in range(*blk[j])]);Ys=torch.cat([act[:,d] for j in js for d in range(*blk[j])]);p=torch.randperm(len(Ys),generator=torch.Generator().manual_seed(0))[:9000];Xs,Zs,Ys=Xs[p],Zs[p],Ys[p]
                B,b=lad(torch.cat([Xs,Zs],1),Ys,3e-4);P,pb=lad(Zs,Ys,3e-4) if i else (torch.zeros(Hd,Hd),s.mu);e=Xs@B[:,:72].T+Zs@B[:,72:].T+b-Zs@P.T-pb;w_,U=torch.linalg.eigh(e.T@e/len(e));s.spec=w_.flip(0)
                s.Bx.append(B[:,:72]);s.Bz.append(B[:,72:]);s.bb.append(b);s.Pz.append(P);s.pb.append(pb);s.U.append(U[:,-s.r:].contiguous())
            z=s.roll(S);zp=torch.cat([s.mu.expand(N,1,Hd),z[:,:-1]],1)
        return s
    def release(s,y,g): z=s.roll(y);D=y.shape[1];return z.repeat_interleave(s.w,1)[:,:D]
    def view(s,z,D,rv):
        zj=z[:,::s.w];O=s.ops(D);o,W=[],[]
        for j in range(zj.shape[1]):
            i=min(j,1);zp=zj[:,j-1] if j else s.mu.expand(len(z),Hd);o.append((zj[:,j]-zp@s.Bz[i].T-s.bb[i])@s.U[i]);W.append(sum(torch.kron(O[j,c][None].contiguous(),(s.U[i].T@s.Bx[i][:,24*c:24*c+24]).contiguous()) for c in range(3)))
        return torch.cat(o,1)/rv**.5,torch.cat(W)/rv**.5
