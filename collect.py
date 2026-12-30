"""all numbers used by figures, tables and text come from here"""
import pickle,numpy as np,os,glob
from scipy.stats import wilcoxon
B=['Mean profile','Same-day forecast','Next-day forecast','Ridge','MLP','GRU','TCN','iTransformer','Transformer','ModernTCN','CSDI','Per-window (DLG)','GMI','Per-window + learned start','TS-Inverse','DPS'];OURS='BackCast'
FO=['dlinear','mlp','patchtst','ttm','bolt'];FN={'dlinear':'DLinear','mlp':'MLP','patchtst':'PatchTST','ttm':'TTM','bolt':'Chronos-Bolt'}
DS=['lcl','goi','heapo','iflex','dkheat'];DN={'lcl':'UK','goi':'Spain','heapo':'Switzerland','iflex':'Norway','dkheat':'Denmark (heat)'}
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'res/')
def load(ds,seed,f):
    o={}
    for p in('ours','base','rest'):
        q=f'{R}main_{ds}_{seed}_{f}_{p}.pkl'
        if os.path.exists(q): o.update(pickle.load(open(q,'rb')))
    return o
def main(ds='lcl',f='dlinear',seeds=(0,1,2)):
    """per-home metrics of every method, homes of all seeds stacked; only seeds where both parts exist"""
    O=[load(ds,s,f) for s in seeds];O=[o for o in O if OURS in o and 'Next-day forecast' in o];M={}
    if not O: return {},0
    for m in B+[OURS,'Joint smoothing only','+ refiner']:
        if all(m in o for o in O): M[m]={k:np.concatenate([o[m][k] for o in O]) for k in('nmae','corr','peak')}
    return M,len(O)
def holm(p): p=np.asarray(p,float);o=np.argsort(p);a=np.empty_like(p);r=0
def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);a=np.empty_like(p);r=0.
    for i,j in enumerate(o): r=max(r,min(1,p[j]*(len(p)-i)));a[j]=r
    return a
def stats(M):
    ks=[k for k in B if k in M];a=M[OURS]['nmae'].astype(float);p=holm([wilcoxon(a,M[k]['nmae'].astype(float),method='approx').pvalue for k in ks]);return {k:dict(nmae=M[k]['nmae'].mean(),win=(a<M[k]['nmae']).mean(),p=q) for k,q in zip(ks,p)}
if __name__=='__main__':
    for ds in DS:
        for f in FO:
            M,n=main(ds,f)
            if not n: continue
            s=stats(M);b=min(s,key=lambda k:s[k]['nmae']);print(f'{ds:7s}{f:9s} seeds {n} homes {len(M[OURS]["nmae"])} BackCast {M[OURS]["nmae"].mean():.4f} | best {b} {s[b]["nmae"]:.4f} win {s[b]["win"]:.2f} p {s[b]["p"]:.1e} | gain {1-M[OURS]["nmae"].mean()/s[b]["nmae"]:.1%}',{k:round(float(v['nmae']),3) for k,v in s.items()})
