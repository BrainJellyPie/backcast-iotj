from lib import *
import sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from collect import *
Y=pickle.load(open(R+'why.pkl','rb'));FC={'dlinear':NAVY,'mlp':TEAL,'patchtst':SAGE,'ttm':OCHRE,'bolt':PLUM};MK={'dlinear':'o','mlp':'D','patchtst':'s','ttm':'^','bolt':'v'}
fig=plt.figure(figsize=(W,2.96))
def lt(ax,s,dx=-26,dy=-7): ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',fontsize=9.6,fontweight='bold')
# (a) error by day, overlap on and off
ax=fig.add_axes([.062,.592,.345,.392]);d=np.arange(1,35);rd=np.minimum(np.minimum(d,7),35-d+0);rd=np.array([min(k,7,34-k+1) for k in d]);b=ax.twinx();b.bar(d,rd,width=.86,color=mix('#FFFFFF',OCHRE,.28),lw=0,zorder=0);b.set_ylim(0,21);b.set_yticks([0,7]);b.spines['right'].set_visible(True);b.spines['right'].set_bounds(0,7);b.set_ylabel('releases that\nread the day',fontsize=8,labelpad=2,color=mix(OCHRE,'#000000',.25),linespacing=.95);b.yaxis.set_label_coords(1.06,.2);b.tick_params(axis='y',colors=mix(OCHRE,'#000000',.25));ax.set_zorder(2);ax.patch.set_visible(False)
s_=Y['day'];ax.plot(d,s_['single'],color=SLATE,lw=1.4,marker='x',ms=3.2,mew=.8);ax.plot(d,s_['joint'],color=NAVY,lw=1.3,marker='o',ms=2.8);ax.plot(d,s_['full'],color=BRICK,lw=1.6,marker='o',ms=3);ax.set_xlim(.3,34.7);ax.set_ylim(0,.56);ax.set_xticks([1,7,14,21,28,34]);ax.set_xlabel('day of the record',labelpad=1);ax.set_ylabel('NMAE');grid(ax);ax.text(20,.385,'one release at a time',color=SLATE,ha='center',fontsize=8.2,fontweight='semibold');ax.text(12,.165,'joint smoothing',color=NAVY,ha='left',fontsize=8.2,fontweight='semibold');ax.text(28.2,.035,'+ refiner',color=BRICK,ha='center',fontsize=8.2,fontweight='semibold') if False else ax.text(21.5,.03,'full BackCast',color=BRICK,ha='left',fontsize=8.2,fontweight='semibold');lt(ax,'a')
# (b) spectra
ax=fig.add_axes([.527,.592,.19,.392]);ax.axhspan(1,3e3,color=mix('#FFFFFF',SAGE,.12),lw=0);ax.axhline(1,color=SAGE,lw=.9)
for f in FO: s_=np.exp(np.log(np.maximum(Y[f]['s'],1e-6)).mean(0));ax.plot(np.arange(1,len(s_)+1)/Y[f]['T'],s_,color=FC[f],lw=1.4,label=FN[f])
ax.set_yscale('log');ax.set_ylim(5e-3,1e3);ax.set_xlim(0,.86);ax.set_xticks([0,.2,.4,.6,.8]);ax.set_xticklabels(['0','.2','.4','.6','.8']);ax.set_yticks([.01,1,100]);ax.set_yticklabels(['0.01','1','100']);ax.minorticks_off();ax.set_xlabel('directions / hidden hours',labelpad=1);ax.set_ylabel('signal / noise',labelpad=1);ax.text(.835,330,'readable',fontsize=8,color=mix(SAGE,'#000000',.3),fontweight='semibold',ha='right',va='center');lt(ax,'b')
# (c) one curve for everything
ax=fig.add_axes([.795,.592,.198,.392]);P=[]
for f in FO:
    q=R+f'x_days_lcl_0_{f}.pkl'
    if os.path.exists(q): S=pickle.load(open(q,'rb'));k=sorted({a for a,_ in S});ax.scatter([S[(d,'BackCast')]['unres'].mean() for d in k],[S[(d,'BackCast')]['nmae'].mean() for d in k],s=15,marker=MK[f],color=FC[f],ec='w',lw=.4,zorder=4)
for q in glob.glob(R+'x_miss_*')+glob.glob(R+'x_round_*'): S=pickle.load(open(q,'rb'));k=sorted({a for a,_ in S});ax.scatter([S[(d,'BackCast')]['unres'].mean() for d in k],[S[(d,'BackCast')]['nmae'].mean() for d in k],s=11,marker='P',fc='w',ec=SLATE,lw=.8,zorder=3)
for q in glob.glob(R+'def_lcl_[12]_dlinear_*few*.pkl'):
    S=pickle.load(open(q,'rb'));ax.scatter([a['unres'] for a in S if a['cls']=='FewNumbers'],[a['att']['BackCast'] if 0 else min(a['att'].values()) for a in S if a['cls']=='FewNumbers'],s=22,marker='*',color=BRICK,ec='w',lw=.3,zorder=5)
from scipy.stats import spearmanr;Q=np.concatenate([np.asarray(c.get_offsets()) for c in ax.collections]);print('panel c, points',len(Q),'rank correlation %.3f'%spearmanr(Q[:,0],Q[:,1])[0]);ax.set_xlim(0,1);ax.set_ylim(0,.54);ax.set_yticks([0,.2,.4]);ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','0.5','1']);ax.set_xlabel('variance left per hour',labelpad=1);ax.set_ylabel('NMAE',labelpad=1);grid(ax);lt(ax,'c',dx=-24)
# (d) ablation
ax=fig.add_axes([.215,.118,.39,.335]);A={f:pickle.load(open(R+f'x_ablate_lcl_0_{f}.pkl','rb')) for f in('dlinear','patchtst')};rows=[('full','full BackCast'),('no annealing','no annealing'),('no second smoothing','no second smoothing'),('Adam instead of Gauss-Newton','Adam, not Gauss-Newton'),('uncorrelated prior','uncorrelated prior'),('joint smoothing','no refiner'),('flat prior','no population prior'),('one release at a time + refiner','no overlap')]
for f,mk,c,dy in(('dlinear','o',NAVY,-.0),('patchtst','s',SAGE,0)):
    v=[A[f][k]['nmae'].mean() for k,_ in rows];ax.plot(v,range(len(rows)),color=c,lw=.9,alpha=.35,zorder=2);ax.axvline(v[0],color=c,lw=.8,ls=(0,(2,1.6)),zorder=1)
    for i,q in enumerate(v): ax.scatter(q,i,s=24,marker=mk,color=BRICK if i==0 else c,ec='w',lw=.5,zorder=4)
ax.set_yticks(range(len(rows)));ax.set_yticklabels([b for _,b in rows],fontsize=8);ax.get_yticklabels()[0].set_color(BRICK);ax.get_yticklabels()[0].set_fontweight('semibold');ax.invert_yaxis();ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_xlim(.09,.385);ax.set_xlabel('NMAE',labelpad=1);grid(ax,'x');ax.annotate('d',(0,1),xycoords='axes fraction',xytext=(-107,-6),textcoords='offset points',fontsize=9.6,fontweight='bold')
# (e) the attacker knows its own error
ax=fig.add_axes([.7,.118,.293,.335]);g=np.random.default_rng(0)
for f in FO:
    O=load('lcl',0,f)
    if 'BackCast' not in O: continue
    p=O['_post'];c=O['_c'];z=g.standard_normal((40,)+p['mr'].shape).astype(np.float32);x2=np.exp(p['mr'])-c;pr=np.abs(np.exp(p['mr']+p['br']*z)-c-x2).mean(0).mean(1)/O['BackCast']['rec'].mean(1);ax.scatter(pr,O['BackCast']['nmae'],s=9,marker=MK[f],color=FC[f],alpha=.75,lw=0,label=FN[f])
ax.plot([0,.5],[0,.5],color=INK,lw=.7,ls=(0,(3,1.5)));ax.set_xlim(0,.5);ax.set_ylim(0,.76);ax.set_xticks([0,.2,.4]);ax.set_yticks([0,.2,.4,.6]);ax.set_xlabel('error the attacker expects',labelpad=1);ax.set_ylabel('actual error',labelpad=1);grid(ax,'both');ax.legend(loc='upper left',bbox_to_anchor=(-.02,1.05),ncols=2,markerscale=1.6,handletextpad=.1,columnspacing=.5,labelspacing=.1,borderaxespad=0);lt(ax,'e',dx=-24)
boxcheck(fig);save(fig,'fig4_why')
