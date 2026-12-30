"""what a recovered history tells: peak hour, high-load events, away days, first activity of the morning, daily total. Works on saved reconstructions."""
import numpy as np,pickle,glob,sys
from sklearn.metrics import average_precision_score,roc_auc_score
def facts(x):                                                                # x (N,816) -> per home facts
    d=x.reshape(len(x),-1,24);lv=x.mean(1);night=np.quantile(d[:,:,1:5].mean(2),.5,axis=1)
    return dict(peak=d.argmax(2),event=d>2.5*lv[:,None,None],day=d.sum(2),act=d[:,:,7:23].max(2)-night[:,None],wake=np.array([[next((h for h in range(4,13) if v[h]>n+.35*(l)),12) for v in q] for q,n,l in zip(d,night,lv)]))
def measure(t,r):
    T,R=facts(t),facts(r);dt,dr=t.reshape(len(t),-1,24),r.reshape(len(r),-1,24);lv=t.mean(1)[:,None,None];o={}
    k=np.abs(T['peak']-R['peak']);k=np.minimum(k,24-k);o['peak_exact']=(k==0).mean(1);o['peak_1h']=(k<=1).mean(1)
    y=T['event'].ravel();s=(dr/lv).ravel();o['event_ap']=average_precision_score(y,s);o['event_base']=y.mean()
    # quiet day: activity between 07 and 23 h below 35 % of the home's median day, i.e. nobody seems to be in
    m=np.median(T['act'],1,keepdims=True);q=T['act']<.35*m;mr=np.median(R['act'],1,keepdims=True);sc=-(R['act']/np.maximum(mr,1e-6));h=(q.sum(1)>0);o['away_auc']=roc_auc_score(q[h].ravel(),sc[h].ravel());o['away_ap']=average_precision_score(q[h].ravel(),sc[h].ravel());o['away_n']=(int(q.sum()),int(h.sum()),float(q[h].mean()))
    o['day_err']=(np.abs(T['day']-R['day']).mean(1)/T['day'].mean(1));o['wake_err']=np.abs(T['wake']-R['wake']).mean(1);w=(T['wake']-T['wake'].mean(1,keepdims=True)).ravel();w2=(R['wake']-R['wake'].mean(1,keepdims=True)).ravel();o['wake_corr']=float(np.corrcoef(w,w2)[0,1]);return o
if __name__=='__main__':
    for f in ('dlinear','mlp','patchtst','ttm','bolt'):
        try: O=pickle.load(open(f'res/main_lcl_0_{f}_ours.pkl','rb'))
        except Exception: continue
        t=O['_truth'];r=O['BackCast']['rec'];n=len(t);nd=np.concatenate([np.repeat(O['_pub'][:,:1,0],6,1),O['_pub'][:,:,0]],1).reshape(n,-1)
        for nm,x in (('BackCast',r),('forecast itself',nd)): m=measure(t,x);print(f,nm,{k:(round(float(np.mean(v)),3) if not isinstance(v,tuple) else v) for k,v in m.items()})
