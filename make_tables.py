"""every table of the study from the saved results -> paper_tables.txt, tables/*.tex, experiment_data.npy"""
from collect import *
from reveal import measure
import sys
out=[];W=lambda *a:out.append(' '.join(str(x) for x in a));os.makedirs('tables',exist_ok=True);DATA={}
def X(n): q=R+f'x_{n}.pkl';return pickle.load(open(q,'rb')) if os.path.exists(q) else None
def boot(a,b=None,n=5000,seed=0):
    g=np.random.default_rng(seed);i=g.integers(0,len(a),(n,len(a)));v=a[i].mean(1) if b is None else 1-a[i].mean(1)/b[i].mean(1);return np.quantile(v,[.025,.975])
W('TABLE 1. Recovery error (NMAE) on London test homes, 28 releases. Mean over homes of all splits; [seeds/homes]');rows=B+[OURS];cols=[main('lcl',f) for f in FO];W('%-28s'%'method',*['%-14s'%FN[f] for f in FO])
W('%-28s'%'splits / homes',*['%-14s'%(f'{n}/{len(m[OURS]["nmae"])}' if n else '-') for m,n in cols]);TX=[]
def cell(f,m):
    v=[]
    for s in range(3):
        o=load('lcl',s,f)
        if m in o and OURS in o: v.append(o[m]['nmae'])
    return np.concatenate(v) if v else None,len(v)
T1={}
for m in rows:
    c=[cell(f,m) for f in FO];T1[m]=[None if v is None else float(v.mean()) for v,_ in c];W('%-28s'%m,*['%-14s'%('-' if v is None else f'{v.mean():.4f} ({n})') for v,n in c]);TX.append(m+' & '+' & '.join('--' if v is None else (r'\textbf{%.3f}'%v.mean() if m==OURS else '%.3f'%v.mean()) for v,_ in c)+r' \\')
DATA['main']=T1;open('tables/main.tex','w').write('\\begin{tabular}{lccccc}\n\\toprule\nAttack & '+' & '.join(FN[f] for f in FO)+' \\\\\n\\midrule\n'+'\n'.join(TX[:-1])+'\n\\midrule\n'+TX[-1]+'\n\\bottomrule\n\\end{tabular}\n')
W('\nTABLE 2. BackCast against the strongest other attack, home by home (Wilcoxon signed rank, Holm over all compared attacks); only splits where both exist')
for f in FO:
    m,n=main('lcl',f)
    if not n: continue
    s=stats(m);b=min(s,key=lambda k:s[k]['nmae']);ci=boot(m[OURS]['nmae'],m[b]['nmae']);W(f"{FN[f]:13s} {m[OURS]['nmae'].mean():.4f} vs {s[b]['nmae']:.4f} ({b}); reduction {1-m[OURS]['nmae'].mean()/s[b]['nmae']:.1%} [{ci[0]:.1%}, {ci[1]:.1%}]; better in {s[b]['win']:.0%} of {len(m[OURS]['nmae'])} homes; largest Holm p {max(v['p'] for v in s.values()):.1e}; shape corr {m[OURS]['corr'].mean():.3f}; peak hit {m[OURS]['peak'].mean():.3f}")
W('\nTABLE 3. Splits: BackCast NMAE per split');[W(FN[f],*[f"{load('lcl',s,f)[OURS]['nmae'].mean():.4f}" for s in range(3) if OURS in load('lcl',s,f)]) for f in FO]
W('\nTABLE 4. Five countries (split 0 outside the UK)')
for ds in DS:
    for f in('dlinear','ttm'):
        m,n=main(ds,f)
        if n: s=stats(m);b=min(s,key=lambda k:s[k]['nmae']);W(f"{DN[ds]:15s} {FN[f]:8s} BackCast {m[OURS]['nmae'].mean():.4f} corr {m[OURS]['corr'].mean():.3f} | best other {b} {s[b]['nmae']:.4f} | next-day release {m['Next-day forecast']['nmae'].mean():.4f} | reduction {1-m[OURS]['nmae'].mean()/s[b]['nmae']:.1%} | wins {s[b]['win']:.0%} of {len(m[OURS]['nmae'])} | max Holm p {max(v['p'] for v in s.values()):.1e} | compared {len(s)}")
        else:
            o=load(ds,0,f)
            if OURS in o: W(DN[ds],FN[f],'BackCast only %.4f'%o[OURS]['nmae'].mean())
W('\nTABLE 5. Days of releases (NMAE) and resolved share')
for f in FO:
    S=X(f'days_lcl_0_{f}')
    if S: k=sorted({a for a,_ in S});W(FN[f],{d:tuple(round(float(S[(d,m)]['nmae'].mean()),4) for m in('BackCast','Joint smoothing only','Transformer') if (d,m) in S) for d in k})
L=pickle.load(open(R+'law.pkl','rb')) if os.path.exists(R+'law.pkl') else {}
W('unresolved share (whitened):',{str(k):round(float(v.mean()),3) for k,v in L.items()})
W('\nTABLE 6. Ablation (NMAE)');[W(FN[f],{k:round(float(v['nmae'].mean()),4) for k,v in X(f'ablate_lcl_0_{f}').items()}) for f in('dlinear','patchtst') if X(f'ablate_lcl_0_{f}')]
W('\nTABLE 7. Attacker knowledge (NMAE of the frozen full method; first 60 homes of split 0)')
for q in('black_lcl_0_patchtst','warm_lcl_0_patchtst','black_lcl_0_trees','black_lcl_0_dlinear','drift_lcl_0_patchtst','drift_lcl_0_mlp'):
    S=X(q)
    if S: ks=[];[ks.append(a) for a,_ in S if a not in ks];W(q,{a:round(float(S[(a,'BackCast' if (a,'BackCast') in S else 'Transformer')]['nmae'][:60].mean()),4) for a in ks},'| stopping after the refiner',{a:round(float(S[(a,'refined')]['nmae'][:60].mean()),4) for a in ks if (a,'refined') in S},'homes',min(60,len(next(iter(S.values()))['nmae'])))
W('rounding (kWh)',{a:(round(float(X('round_lcl_0_dlinear')[(a,'BackCast')]['nmae'].mean()),4),round(float(X('round_lcl_0_dlinear')[(a,'Transformer')]['nmae'].mean()),4)) for a in sorted({k for k,_ in X('round_lcl_0_dlinear')})}) if X('round_lcl_0_dlinear') else None
for f in('dlinear','patchtst'):
    S=X(f'miss_lcl_0_{f}')
    if S: W('releases lost',FN[f],{a:round(float(S[(a,'BackCast')]['nmae'].mean()),4) for a in sorted({k for k,_ in S})})
if X('quant_lcl_0_bolt'): W('interval release, Chronos-Bolt',{str(k):round(float(v['nmae'].mean()),4) for k,v in X('quant_lcl_0_bolt').items()})
if X('context_lcl_0_dlinear'): W('context length',{str(k):round(float(v['nmae'].mean()),4) for k,v in X('context_lcl_0_dlinear').items()})
W('\nTABLE 7b. Interval of the attacker (refiner): coverage of the nominal 90 % interval, expected against actual error per home')
for f in FO:
    for s in range(3):
        O=load('lcl',s,f)
        if OURS not in O: continue
        P=O['_post'];cc=O['_c'];lt_=np.log(O['_truth']+cc);z=np.random.default_rng(0).standard_normal((32,)+P['mr'].shape,dtype=np.float32);x3=O[OURS]['rec'];e=np.abs(np.exp(P['mr']+P['br']*z)-cc-x3).mean(0).mean(1)/x3.mean(1);W(f'{FN[f]:13s} split {s} coverage {(np.abs(lt_-P["mr"])<1.645*P["br"]).mean():.3f} expected {e.mean():.3f} actual {O[OURS]["nmae"].mean():.3f} correlation {np.corrcoef(e,O[OURS]["nmae"])[0,1]:.2f}')
W('\nTABLE 8. What a recovered history reveals (split 0)')
for f in FO:
    O=load('lcl',0,f)
    if OURS not in O: continue
    t=O['_truth'];nd=np.concatenate([np.repeat(O['_pub'][:,:1,0],6,1),O['_pub'][:,:,0]],1)
    nd=nd.reshape(len(t),-1) if nd.shape[1]*24==t.shape[1] or nd.ndim==3 else nd
    for nm,x in((OURS,O[OURS]['rec']),('published',nd)):
        if x.shape!=t.shape: continue
        M=measure(t,x);W(f'{FN[f]:13s}{nm:10s}',{k:(round(float(np.mean(v)),3) if not isinstance(v,tuple) else v) for k,v in M.items()})
W('\nTABLE 9. Release mechanisms, DLinear, London splits 1 and 2 (200 homes that no defense had seen)')
def deft(ds,f,seeds):
    A=[]
    for s in seeds:
        for q in glob.glob(f'{R}def_{ds}_{s}_{f}_*.pkl'):
            for r in pickle.load(open(q,'rb')): r=dict(r);r['seed']=s;A.append(r)
    base={r['seed']:r['cost'].mean() for r in A if r['mech']=='none'};K={}
    for r in A: K.setdefault((r['cls'],round(r['par'],4),r['rw'],r['mech'].startswith('lap')),{})[r['seed']]=r
    for k,v in sorted(K.items(),key=lambda q:(q[0][0],np.mean([r['cost'].mean() for r in q[1].values()]))):
        if len(v)==len(base): W('%-12s %-9s forecast NMAE %.4f (+%.2f%%) portfolio %.4f | strongest attack %.4f corr %.2f peak %.2f | by %s'%(k[0]+('-L' if k[3] else ''),k[2] if k[0]=='FewNumbers' else k[1],np.mean([r['cost'].mean() for r in v.values()]),100*(np.mean([r['cost'].mean() for r in v.values()])/np.mean(list(base.values()))-1),np.mean([r['agg'] for r in v.values()]),np.mean([r['e'].mean() for r in v.values()]),np.mean([r['corr'] for r in v.values()]),np.mean([r['peak'] for r in v.values()]),[r['best'] for r in v.values()]))
deft('lcl','dlinear',(1,2))
for a in(('lcl','patchtst',(1,)),('goi','dlinear',(0,))):
    if glob.glob(f'{R}def_{a[0]}_{a[2][0]}_{a[1]}_*.pkl'): W('--',a);deft(*a)
W('\nTABLE 10. Cost of the guard (r = 16, w = 2 to 28) at the attack error that another rule reaches, linear between tested settings; no-guard point included')
def cur(ds,seeds,f):
    A=[]
    for s in seeds:
        for q in glob.glob(f'{R}def_{ds}_{s}_{f}_*.pkl'):
            for r in pickle.load(open(q,'rb')): r=dict(r);r['s']=s;A.append(r)
    base={r['s']:r['cost'].mean() for r in A if r['mech']=='none'};K={}
    for r in A: K.setdefault((r['cls'],round(r['par'],4),r['rw'],r['mech'][:3]=='lap'),{})[r['s']]=r
    return [(k,100*(np.mean([r['cost'].mean() for r in v.values()])/np.mean(list(base.values()))-1),np.mean([r['e'].mean() for r in v.values()])) for k,v in K.items() if len(v)==len(base)]
for a in(('lcl',(1,2),'dlinear'),('lcl',(1,),'patchtst'),('goi',(0,),'dlinear')):
    if not all(glob.glob(f'{R}def_{a[0]}_{s}_{a[2]}_*.pkl') for s in a[1]): continue
    o=cur(*a);g=sorted([(e,c) for k,c,e in o if k[0]=='FewNumbers' and k[2] in((16,2),(16,4),(16,7),(16,14),(16,28))]+[(e,c) for k,c,e in o if k[0]=='Identity']);ge,gc=map(np.array,zip(*g));W('--',a,'smallest protected point of the guard',round(float(ge[1]),3))
    for k,c,e in sorted(o,key=lambda q:(q[0][0],q[1])):
        if k[0] not in('FewNumbers','Identity') and ge[1]<=e<ge.max(): W('%-12s %-7s cost %.2f%% attack %.3f | guard costs %.2f%% (%.0f%% less)'%(k[0]+('-L' if k[3] else ''),k[1],c,e,np.interp(e,ge,gc),100*(1-np.interp(e,ge,gc)/c)))
open('paper_tables.txt','w').write('\n'.join(x for x in out)+'\n');np.save('experiment_data.npy',DATA,allow_pickle=True);print('\n'.join(out))
