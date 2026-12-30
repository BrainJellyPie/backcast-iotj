"""independent checks: metrics recomputed with plain loops, home separation, releases reproduced, attack never sees the readings"""
import numpy as np,pickle,glob,os
from common import *
ok=True
def say(c,*a):
    global ok;ok&=bool(c);print('ok ' if c else 'BAD',*a)
# 1 metrics
n=0;mx=0
for q in sorted(glob.glob('res/main_*_*.pkl')):
    O=pickle.load(open(q,'rb'));t=O['_truth']
    for k,v in O.items():
        if k[0]=='_' or v.get('rec') is None: continue
        r=v['rec']
        for i in range(0,len(t),7):
            e=sum(abs(float(a)-float(b)) for a,b in zip(r[i],t[i]))/float(sum(float(b) for b in t[i]));mx=max(mx,abs(e-float(v['nmae'][i])));n+=1
say(mx<2e-5,f'{n} home scores recomputed with plain loops, largest difference {mx:.1e}')
# 2 separation
for ds in('lcl','goi','heapo','iflex','dkheat'):
    A={};
    for s in range(3 if ds=='lcl' else 1):
        o,h,v,t=split(ds,s);P={x.tobytes() for x in np.concatenate([o,h,v])};T=[x.tobytes() for x in t];say(not(P&set(T)),ds,s,'no test home among operator, shadow or validation homes',len(P),len(T));A[s]=set(T);S1={x.tobytes() for x in o};S2={x.tobytes() for x in h};say(not(S1&S2),ds,s,'operator and shadow homes are different')
    if len(A)>1: say(not(A[0]&A[1]) and not(A[1]&A[2]) and not(A[0]&A[2]),ds,'test homes of the splits are different')
# 3 releases
for f_ in('dlinear','patchtst'):
    O=pickle.load(open(f'res/main_lcl_0_{f_}_ours.pkl','rb'));op,sh,va,vi=split('lcl',0);f=make(f_,op,0);x=fixed(vi,100,816);y=release(f,x,28,.01);say(np.abs(y.numpy()-O['_pub']).max()<1e-6,f_,'releases reproduced from the readings');z=np.stack([f(x[:1,24*d:24*d+168]).numpy()[0,0] for d in(0,5,27)]);say(np.abs(np.round(z/.01)*.01-O['_pub'][0,[0,5,27],0]).max()<1e-5,f_,'window order checked by hand')
# 4 the attack receives releases only: same output when the readings are destroyed after the release, and no skill on releases of other homes
op,sh,va,vi=split('lcl',0);f=make('dlinear',op,0);ref=build_refiner('lcl',0,False);x=fixed(vi,20,816);y=release(f,x,28,.01);xs=draw(sh,400,816,10);pr=Prior(release(f,xs,28,.01),xs);a=backcast(f,y,pr,ref,816,.01)['x3'];keep=x.clone();x.zero_();b=backcast(f,y,pr,ref,816,.01)['x3'];say(torch.equal(a,b),'output does not change when the readings are erased');e=nmae(a,keep).mean()
lv=keep.mean(1,keepdim=True);w=nmae(a.roll(1,0)/a.roll(1,0).mean(1,keepdim=True)*lv,keep).mean();say(w>.45,f'own home {e:.3f}, history of another home scaled to the same level {w:.3f}')
# 5 published residual: recovered histories reproduce the releases
r=(release(f,a,28,0)-y).abs();say(r.mean()<.01,f'recovered histories reproduce the releases within {1000*r.mean():.1f} Wh on average (rounding step 10 Wh)')
# 6 release rules: attack error and forecast cost recomputed from the saved releases with plain loops; a guard sends new numbers only on refresh days
import glob
for sd in(1,2):
    T_=fixed(split('lcl',sd)[3],100,840).numpy();w1=w2=0.;n=0
    for q in glob.glob(f'res/def_lcl_{sd}_dlinear_*.pkl'):
        for r in pickle.load(open(q,'rb')):
            for i in range(0,100,9):
                t=T_[i][:816];w1=max(w1,abs(sum(abs(float(a)-float(b)) for a,b in zip(np.maximum(r['rec'][i],0),t))/816/float(t.mean())-float(r['e'][i])));n+=1
            z=r['z'];y=T_[:,168:840].reshape(100,28,24);c=np.abs(z-y).mean((1,2))/y.mean((1,2));w2=max(w2,float(np.abs(c-r['cost']).max()))
    say(w1<2e-4 and w2<2e-4,f'defense split {sd}: {n} attack scores and all forecast costs recomputed, largest differences {w1:.1e} and {w2:.1e}')
# 7 nominal 90 % interval of the attacker, counted hour by hour
O=pickle.load(open('res/main_lcl_1_mlp_ours.pkl','rb'));P=O['_post'];c=O['_c'];hit=tot=0
for i in range(0,100,5):
    for h in range(816): lo,hi=np.exp(P['mr'][i,h]-1.645*P['br'][i,h])-c[i,0],np.exp(P['mr'][i,h]+1.645*P['br'][i,h])-c[i,0];hit+=lo<=O['_truth'][i,h]<=hi;tot+=1
say(.85<hit/tot<.95,f'coverage counted on {tot} hours {hit/tot:.3f}')
print('ALL OK' if ok else 'PROBLEM')
