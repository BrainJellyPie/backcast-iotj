from lib import *
import sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));os.chdir('..');from collect import *;from reveal import *;import common as Cm;os.chdir('fig')
def lt(ax,s,dx=-26,dy=-7): ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',fontsize=9.6,fontweight='bold')
def rd(ds,f,seeds): 
    A=[]
    for s in seeds:
        for q in glob.glob(f'{R}def_{ds}_{s}_{f}_*.pkl'):
            for r in pickle.load(open(q,'rb')): r=dict(r);r['seed']=s;A.append(r)
    return A
def table(A):
    """mechanism setting -> cost increase in percent and strongest attack, homes of all splits pooled; the strongest attack is chosen per split on the mean"""
    K={};base={r['seed']:r['cost'].mean() for r in A if r['mech']=='none'}
    for r in A: K.setdefault((r['mech'].replace('S','').replace('14',''),round(r['par'],4),r['rw']),{})[r['seed']]=r
    n=len(base);return {k:dict(cost=100*(np.mean([r['cost'].mean() for r in v.values()])/np.mean([base[s] for s in v])-1),att=np.mean([r['e'].mean() for r in v.values()]),corr=np.mean([r['corr'] for r in v.values()]),unres=np.mean([r['unres'] for r in v.values()]),runs=v) for k,v in K.items() if len(v)==n}
A=rd('lcl','dlinear',(1,2));T=table(A);G={};[G.setdefault(k[0],[]).append((v['cost'],v['att'],k)) for k,v in T.items()]
fig=plt.figure(figsize=(W,2.95));ax=fig.add_axes([.068,.125,.332,.862])
ST={'few':('BackCast guard',BRICK,'o'),'hold':('hold for days',TEAL,'s'),'code':('profile codebook',PLUM,'D'),'lowrank':('low rank',SAGE,'^'),'fourier':('Fourier noise',OCHRE,'v'),'gauss':('Gaussian channel',NAVY,'P'),'laplace':('Laplace noise',SLATE,'X'),'round':('rounding','#9A6B4F','h'),'ma':('moving average','#7C93A8','p'),'ar':('correlated noise','#B08BA5','<'),'input':('noisy readings','#8E9B5A','>')}
p0=T[[k for k in T if k[0]=='none'][0]];
for g_ in ('input','ar','ma','round','laplace','gauss','fourier','lowrank','code','hold','few'):
    if g_ not in G: continue
    v=sorted(G[g_]) if g_!='few' else sorted([q for q in G[g_] if q[2][2][0]==16 and q[2][2][1]>1],key=lambda q:q[2][2][1]);nm,c,mk=ST[g_];f_=g_=='few';ax.plot([p0['cost']]+[a for a,_,_ in v],[p0['att']]+[b for _,b,_ in v],color=c,lw=2.2 if f_ else 1.1,alpha=1 if f_ else .85,marker=mk,ms=5 if f_ else 3.8,mec='w',mew=.5,label=nm,zorder=6 if f_ else 3,markevery=slice(1,None))
ax.scatter(0,p0['att'],s=42,marker='o',fc='w',ec=INK,lw=1.2,zorder=7);ax.set_xlim(-.6,15.4);ax.set_xticks([0,5,10,15]);ax.set_yticks([.1,.2,.3,.4]);ax.set_ylim(.04,.442);ax.set_xlabel('forecast error added (%)',labelpad=1);ax.set_ylabel('NMAE of the strongest attack',labelpad=2);grid(ax,'both');h,l=ax.get_legend_handles_labels();ax.legend(h[::-1],l[::-1],loc='lower right',ncols=2,bbox_to_anchor=(1.035,-.015),labelspacing=.12,columnspacing=.45,handlelength=1.05,handletextpad=.3,borderaxespad=.1,fontsize=7.7);lt(ax,'a',dx=-33,dy=-6)
# (b) count the numbers
ax=fig.add_axes([.468,.592,.165,.393]);xx=np.linspace(0,1,50);ax.fill_between(xx,0,1-xx,color=mix('#FFFFFF',SLATE,.2),lw=0);ax.plot(xx,1-xx,color=INK,lw=1.);LW=pickle.load(open(R+'law.pkl','rb')) if os.path.exists(R+'law.pkl') else {}
FC={'dlinear':NAVY,'mlp':TEAL,'patchtst':SAGE,'ttm':OCHRE,'bolt':PLUM};MK={'dlinear':'o','mlp':'D','patchtst':'s','ttm':'^','bolt':'v'}
for k,v in LW.items():
    if k[0]!='guard': f,D=k;wk=22 if f=='ttm' else 7;ax.scatter(D/(D+wk-1),v.mean(),s=13,color=FC[f],marker=MK[f],ec='w',lw=.35,zorder=4)
    else: ax.scatter(k[1]*int(np.ceil(28/k[2]))/816,v.mean(),s=44,marker='*',color=BRICK,ec='w',lw=.35,zorder=5)
ax.text(.05,.09,'no attack can\nreach here',fontsize=8,color=SLATE,linespacing=.95,va='bottom');ax.set_xlim(0,1);ax.set_ylim(0,1.03);ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','.5','1']);ax.set_yticks([0,.5,1]);ax.set_yticklabels(['0','.5','1']);ax.set_xlabel('numbers / hidden hours',labelpad=1);ax.set_ylabel('unresolved',labelpad=1);grid(ax,'both');lt(ax,'b',dx=-24)
# (c) the same home without and with the guard
sd=1;_,_,_,vi=[None]*4;os.chdir('..');vi=Cm.split('lcl',sd)[3];tv=Cm.fixed(vi,100,840).numpy();os.chdir('fig');truth=tv[:,:816];act=np.stack([tv[:,168+24*d:192+24*d] for d in range(28)],1)
kf=[k for k in T if k[0]=='few' and k[2]==(16,7)][0];kn=[k for k in T if k[0]=='none'][0];rn,rf=T[kn]['runs'][sd],T[kf]['runs'][sd];H_=int(os.environ.get('HOME_ID','28'));vm=np.quantile(truth[H_],.985)
for j,(Z,nm,c) in enumerate(((truth[H_],'private',INK),(rn['rec'][H_],'no guard',INK),(rf['rec'][H_],'guard',BRICK))):
    ax=fig.add_axes([.7+j*.1,.592,.0925,.335]);ax.imshow(Z.reshape(-1,24),cmap=HEAT,vmin=0,vmax=vm,aspect='auto',interpolation='nearest',extent=(0,24,34,0));[s.set_visible(True) for s in ax.spines.values()];ax.set_title(nm,color=c,pad=2.5,fontsize=8.4);ax.set_xticks([0,12]);ax.set_xticklabels(['0','12']);ax.set_yticks([.5,13.5,27.5] if j==0 else [])
    if j==0: ax.set_yticklabels(['1','14','28']);ax.set_ylabel('day',labelpad=0);lt(ax,'c',dx=-24,dy=3)
# (d) what the consumer of the forecast sees
ax=fig.add_axes([.468,.125,.205,.31]);a_=slice(7,10);hh=np.arange(72);ax.fill_between(hh,0,act[H_][a_].ravel(),color=mix('#FFFFFF',SLATE,.3),lw=0,label='load');ax.plot(hh,rn['z'][H_][a_].ravel(),color=OCHRE,lw=1.3,label='forecast');ax.plot(hh,rf['z'][H_][a_].ravel(),color=BRICK,lw=1.3,label='guarded');ax.set_xlim(0,71);ax.set_xticks([12,36,60]);ax.set_xticklabels(['day 15','16','17']);ax.tick_params(axis='x',length=0);ax.set_ylabel('kWh',labelpad=2);ax.set_ylim(0,act[H_][a_].max()*1.35);ax.legend(loc='upper left',ncols=3,handlelength=.8,columnspacing=.45,handletextpad=.25,bbox_to_anchor=(-.03,1.12),borderaxespad=0,fontsize=7.8);lt(ax,'d',dx=-24)
# (e) private facts at the same protection
ax=fig.add_axes([.79,.125,.204,.31]);pk=[('none',None,'no guard',INK,'o'),('laplace',.1,'Laplace',SLATE,'X'),('ma',28,'moving av.','#7C93A8','p'),('hold',7,'hold',TEAL,'s'),('few',(16,7),'guard',BRICK,'o')];F=[('peak_exact','peak hour'),('event_ap','high load'),('away_ap','away days'),('wake_corr','wake-up')]
for m_,par,nm,c,mk in pk:
    k=[k for k in T if k[0]==m_ and (par is None or k[2]==par or abs(k[1]-(par if not isinstance(par,tuple) else 9e9))<1e-6)]
    if not k: continue
    V=[]
    for s_,r in T[k[0]]['runs'].items():
        os.chdir('..');q=Cm.fixed(Cm.split('lcl',s_)[3],100,840).numpy()[:,:816];os.chdir('fig');M=measure(q,r['rec']);V.append([float(np.mean(M[a])) for a,_ in F])
    v=np.mean(V,0);ax.scatter(v,range(4),s=46 if m_=='few' else 24,marker=mk,color=c if m_!='none' else 'w',ec=c if m_=='none' else 'w',lw=1.1 if m_=='none' else .4,label=nm+f' (+{T[k[0]]["cost"]:.1f}%)' if m_!='none' else nm,zorder=5 if m_=='few' else 4)
ax.set_yticks(range(4));ax.set_yticklabels([b for _,b in F]);ax.invert_yaxis();ax.set_ylim(3.5,-.5);ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_xlim(0,1.02);ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','.5','1']);ax.set_xlabel('score of the attacker',labelpad=1);grid(ax,'x');[ax.axhline(i,color='#E4E7EB',lw=.6,zorder=0) for i in range(4)];ax.legend(loc='upper left',bbox_to_anchor=(-.42,1.36),ncols=2,handletextpad=.05,columnspacing=.4,fontsize=7.6,borderaxespad=0) if False else None;lt(ax,'e',dx=-50)
boxcheck(fig);save(fig,'fig7_guard')
for k,v in sorted(T.items(),key=lambda q:(q[0][0],q[1]['cost'])): print(k,'cost +%.2f%% attack %.4f corr %.2f unres %.3f'%(v['cost'],v['att'],v['corr'],v['unres']),[r['best'] for r in v['runs'].values()])
