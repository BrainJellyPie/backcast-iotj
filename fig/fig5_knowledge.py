from lib import *
import sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from collect import *
FC={'dlinear':NAVY,'mlp':TEAL,'patchtst':SAGE,'ttm':OCHRE,'bolt':PLUM,'trees':'#9A6B4F'};MK={'dlinear':'o','mlp':'D','patchtst':'s','ttm':'^','bolt':'v','trees':'P'}
def lt(ax,s,dx=-26,dy=-7): ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',fontsize=9.6,fontweight='bold')
def X(n): 
    q=R+f'x_{n}.pkl';return pickle.load(open(q,'rb')) if os.path.exists(q) else None
def best(S,k): return S[(k,'BackCast')]['nmae'][:60].mean()                    # the frozen full method, the same 60 homes in every curve
fig=plt.figure(figsize=(W,2.62));N_=[100,300,1000,3000,10000,30000]
# (a) weights unknown
ax=fig.add_axes([.064,.155,.31,.835]);Bp=X('black_lcl_0_patchtst');Wp=X('warm_lcl_0_patchtst');Bt=X('black_lcl_0_trees');Bd=X('black_lcl_0_dlinear');M,_=main('lcl','patchtst',(0,));O=load('lcl',0,'patchtst');inv=min(M[k]['nmae'][:60].mean() for k in B if k in M);kn=O['BackCast']['nmae'][:60].mean()
for S,c,mk,nm,ls in ((Bp,SAGE,'s','PatchTST, generic copy',(0,(3,1.3))),(Wp,SAGE,'s','PatchTST, design known','-'),(Bt,FC['trees'],'P','boosted trees, generic copy','-'),(Bd,NAVY,'o','_DLinear','-')):
    if S: op_='PatchTST, generic' in nm;ax.plot(N_,[best(S,n) for n in N_],color=c,lw=1.5,ls=ls,marker=mk,ms=4.6,mfc='w' if op_ else c,mec=c if op_ else 'w',mew=1.1 if op_ else .5,label=nm)
ax.set_xscale('log');ax.set_xlim(75,42000);ax.set_ylim(.08,.468);ax.axhspan(.08,kn,color=mix('#FFFFFF',SAGE,.12),lw=0,zorder=0);ax.axhline(kn,color=SAGE,lw=.9);ax.axhline(inv,color=SLATE,lw=1.,ls=(0,(1,1.2)));ax.text(82,.117,'PatchTST, weights known',fontsize=8,color=mix(SAGE,'#000000',.3),va='top');ax.text(420,kn+.004,'DLinear, generic copy',fontsize=8,color=NAVY,va='bottom');ax.text(40000,inv+.004,'best other attack',fontsize=8,color=SLATE,ha='right',va='bottom') if False else ax.text(170,inv-.004,'best other',fontsize=8,color=SLATE,ha='left',va='top')
ax.set_xticks([100,1000,10000]);ax.set_xticklabels(['100','1k','10k']);ax.minorticks_off();ax.set_xlabel('observed pairs of history and forecast',labelpad=1);ax.set_ylabel('NMAE',labelpad=2);grid(ax);ax.legend(loc='upper right',bbox_to_anchor=(1.02,1.02),labelspacing=.15,borderaxespad=0);lt(ax,'a',dx=-31,dy=-6)
# (b) device copy differs from the attacker's copy
ax=fig.add_axes([.425,.155,.215,.835]);lab=[('int8','8-bit'),('int6','6-bit'),('int4','4-bit'),('tuned 30','30'),('tuned 100','100'),('tuned 300','300'),('tuned 1000','1k')]
for f in ('patchtst','mlp'):
    S=X(f'drift_lcl_0_{f}');S=S if S and ('tuned 1000','BackCast') in S else None
    if not S: continue
    v=[best(S,k) for k,_ in lab];ax.plot([0,1,2],v[:3],color=FC[f],lw=1.5,marker=MK[f],ms=4.6,mec='w',mew=.5,label=FN[f]);ax.plot([3.6,4.6,5.6,6.6],v[3:],color=FC[f],lw=1.5,marker=MK[f],ms=4.6,mec='w',mew=.5);b=load('lcl',0,f)['BackCast']['nmae'][:60].mean();ax.axhline(b,color=FC[f],lw=.8,ls=(0,(2,1.6)))
ax.axvline(2.8,ymin=.1,color='#C6CBD1',lw=.7);ax.set_xticks([0,1,2,3.6,4.6,5.6,6.6]);ax.set_xticklabels(['8','6','4','30','','300','1k']);ax.set_xlim(-.45,7);ax.set_ylim(.08,.468);ax.set_yticklabels([]);ax.text(1,.458,'bits per\nweight',ha='center',va='top',fontsize=8,linespacing=.95);ax.text(5.1,.458,'fine-tuning\nsteps',ha='center',va='top',fontsize=8,linespacing=.95);ax.set_xlabel('change on the device',labelpad=1);grid(ax);ax.legend(loc='lower center',ncols=2,columnspacing=.8,borderaxespad=0,bbox_to_anchor=(.5,.0));lt(ax,'b',dx=-13)
# (c) rounding
ax=fig.add_axes([.7,.655,.13,.335]);S=X('round_lcl_0_dlinear')
if S: k=sorted({a for a,_ in S});ax.plot([1000*a for a in k],[S[(a,'BackCast')]['nmae'].mean() for a in k],color=NAVY,lw=1.5,marker='o',ms=4,mec='w',mew=.5);ax.plot([1000*a for a in k],[S[(a,'Transformer')]['nmae'].mean() for a in k],color=SLATE,lw=1.1,ls=(0,(3,1.3)),marker='x',ms=3.4,mew=.9)
ax.set_xscale('log');ax.set_xticks([1,10,100]);ax.set_xticklabels(['1','10','100']);ax.minorticks_off();ax.set_ylim(0,.55);ax.set_yticks([0,.2,.4]);ax.set_xlabel('rounding (Wh)',labelpad=1);grid(ax);ax.text(1,.305,'inverter',fontsize=8,color=SLATE,va='bottom');ax.text(1,.055,'BackCast',fontsize=8,color=NAVY,va='center') if False else ax.text(400,.03,'BackCast',fontsize=8,color=NAVY,va='bottom',ha='right');lt(ax,'c',dx=-24)
# (d) missing
ax=fig.add_axes([.865,.655,.13,.335])
for f in ('dlinear','patchtst'):
    S=X(f'miss_lcl_0_{f}')
    if S: k=sorted({a for a,_ in S});ax.plot([100*a for a in k],[S[(a,'BackCast')]['nmae'].mean() for a in k],color=FC[f],lw=1.5,marker=MK[f],ms=4,mec='w',mew=.5)
ax.set_xticks([0,25,50,75]);ax.set_ylim(0,.55);ax.set_yticks([0,.2,.4]);ax.set_yticklabels([]);ax.set_xlabel('releases lost (%)',labelpad=1);grid(ax);ax.text(75,.03,'DLinear',fontsize=8,color=NAVY,va='bottom',ha='right');lt(ax,'d',dx=-13)
# (e, f) release of the median alone or with its 80 % interval
S=X('quant_lcl_0_bolt')
for q,(k,xl,lab_,xt) in enumerate((('nmae',.46,'NMAE',[0,.2,.4]),('corr',.72,'shape correlation',[0,.3,.6]))):
    ax=fig.add_axes([(.7,.865)[q],.155,.13,.31])
    for i,D in enumerate((7,14)):
        for j,(nm,c,t) in enumerate((('P50',mix('#FFFFFF',PLUM,.42),'median'),('P10/50/90',PLUM,'+ interval'))):
            v=S[((D,nm),'BackCast')][k].mean();ax.barh(i*2.35+j,v,height=.92,color=c,lw=0);ax.text(.02*xl if q==0 else v-.02*xl,i*2.35+j+.02,t if q==0 else f'{v:.2f}',ha='left' if q==0 else 'right',va='center',fontsize=8,color='w' if j else INK,fontweight='semibold')
    ax.set_yticks([.5,2.85]);ax.set_yticklabels(['7 d','14 d'] if q==0 else []);ax.tick_params(axis='y',length=0);ax.set_ylim(3.9,-.55);ax.set_xlim(0,xl);ax.set_xticks(xt);ax.set_xticklabels([('%.1f'%a) if a else '0' for a in xt]);ax.set_xlabel(lab_,labelpad=1);lt(ax,'ef'[q],dx=(-24,-13)[q],dy=-7)
boxcheck(fig);save(fig,'fig5_knowledge')
