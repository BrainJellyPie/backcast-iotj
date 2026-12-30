from lib import *
R='../res/';D=pickle.load(open(R+'demo_74.pkl','rb'));X={k:pickle.load(open(R+f'x_days_lcl_0_{k}.pkl','rb')) for k in('dlinear','patchtst','ttm','bolt') if os.path.exists(R+f'x_days_lcl_0_{k}.pkl')}
NM={'dlinear':'DLinear','mlp':'MLP','patchtst':'PatchTST','ttm':'TTM','bolt':'Chronos-Bolt'};FC={'dlinear':NAVY,'mlp':TEAL,'patchtst':SAGE,'ttm':OCHRE,'bolt':PLUM};MK={'dlinear':'o','mlp':'D','patchtst':'s','ttm':'^','bolt':'v'}
fig=plt.figure(figsize=(W,2.92));L=.058;x=D['dlinear']['x'].reshape(-1,24);vm=np.quantile(x,.985)
pub=np.concatenate([np.full((6,24),np.nan),D['dlinear']['pub']]);P=[('private',x,INK),('published',pub,INK)]+[(NM[k],D[k]['x3'].reshape(-1,24),BRICK) for k in('dlinear','patchtst','ttm','bolt')]
w=.0975;g=.0085;x0=L
for j,(t,Z,c) in enumerate(P):
    ax=fig.add_axes([x0,.452,w,.436]);im=ax.imshow(Z,cmap=HEAT,vmin=0,vmax=vm,aspect='auto',interpolation='nearest',extent=(0,24,34,0));ax.set_facecolor('#EEF0F2');ax.set_xticks([0,12,24]);ax.set_xticklabels(['0','12','']);ax.set_yticks([.5,13.5,27.5] if j==0 else []);[s.set_visible(True) for s in ax.spines.values()]
    if j==0: ax.set_yticklabels(['1','14','28']);ax.set_ylabel('day',labelpad=0);letter(ax,'a',dx=-14,dy=10)
    ax.set_title(t,color=c,pad=3,fontsize=8.4)
    if j==1: ax.text(12,3,'none yet',ha='center',va='center',fontsize=7.6,color=SLATE)
    x0+=w+g+(.012 if j in(0,1) else 0)
fig.text(L+w+.012,.362,'hour of day',ha='center',va='center',fontsize=8);a0=L+2*(w+g)+.024;a1=x0-g;ln=plt.Line2D([a0,a1],[.968,.968],color=BRICK,lw=1);fig.add_artist(ln);fig.text((a0+a1)/2,.968,'recovered from the releases of',ha='center',va='center',fontsize=8.4,color=BRICK,fontweight='semibold',bbox=dict(fc='w',ec='none',pad=2.5))
cax=fig.add_axes([a1-.235,.353,.135,.018]);cb=fig.colorbar(im,cax=cax,orientation='horizontal');cb.outline.set_linewidth(.4);cb.set_ticks([]);fig.text(a1-.242,.362,'0',ha='right',va='center',fontsize=8);fig.text(a1-.093,.362,f'{vm:.1f} kWh',ha='left',va='center',fontsize=8)
# (b) five days hour by hour
ax=fig.add_axes([L,.072,a1-L,.238]);d0,nd=17,7;s=slice(d0*24,(d0+nd)*24);h=np.arange(nd*24);k='dlinear';mr,br,c=D[k]['mr'][s],D[k]['br'][s],D[k]['c'];lo,hi=np.exp(mr-1.645*br)-c,np.exp(mr+1.645*br)-c
ax.fill_between(h,0,x.ravel()[s],step=None,color=mix('#FFFFFF',NAVY,.16),lw=0,zorder=1);ax.plot(h,x.ravel()[s],color=NAVY,lw=1.5,label='meter readings');ax.fill_between(h,np.clip(lo,0,None),hi,color=BRICK,alpha=.2,lw=0,label='90 % interval');ax.plot(h,D[k]['x3'][s],color=BRICK,lw=1.,label='recovered (DLinear)');p=np.concatenate([np.full(144,np.nan),D[k]['pub'].ravel()])[s];ax.plot(h,p,color=OCHRE,lw=1.1,ls=(0,(3,1.3)),label='published')
ax.set_xlim(0,nd*24-1);ym=max(x.ravel()[s].max(),hi.max() if hi.max()<2*x.max() else x.max());ax.set_ylim(0,ym*1.3);ax.set_xticks([24*i+12 for i in range(nd)]);ax.set_xticklabels([f'day {d0+i+1}' for i in range(nd)]);ax.tick_params(axis='x',length=0);[ax.axvline(24*i,color='#D5D9DE',lw=.6,zorder=0,ymax=.8) for i in range(1,nd)];ax.set_ylabel('kWh',labelpad=2);ax.legend(ncols=4,loc='upper center',bbox_to_anchor=(.5,1.1),borderaxespad=.1,columnspacing=2.2);letter(ax,'b',dx=-14,dy=-2)
# (c) error against days released, (d) unresolved share against the counting law
bx=a1+.075;bw=.985-bx;ax=fig.add_axes([bx,.6,bw,.365]);ds=lambda S:sorted({a for a,_ in S})
S=X['dlinear'];dd=ds(S);ax.plot(dd,[S[(d,'Transformer')]['nmae'].mean() for d in dd],color=SLATE,lw=1.1,ls=(0,(3,1.3)),marker='x',ms=3.6,mew=.9)
for k,S in X.items(): dd=ds(S);ax.plot(dd,[S[(d,'BackCast')]['nmae'].mean() for d in dd],color=FC[k],lw=1.5,marker=MK[k],ms=4,mec='w',mew=.5,label=NM[k])
ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,7,14,28,56]);ax.set_xticklabels([]);ax.minorticks_off();ax.set_ylim(0,.46);ax.set_ylabel('NMAE');grid(ax);letter(ax,'c',dx=-22,dy=-6);ax.plot([],[],color=SLATE,lw=1.1,ls=(0,(3,1.3)),marker='x',ms=3.6,label='inverter')
ax2=fig.add_axes([bx,.125,bw,.42]);g_=np.linspace(0,6,200);D_=2**g_;ax2.fill_between(D_,0,6/(D_+6),color=mix('#FFFFFF',BRICK,.13),lw=0);ax2.plot(D_,6/(D_+6),color=BRICK,lw=1.3)
LW=pickle.load(open(R+'law.pkl','rb')) if os.path.exists(R+'law.pkl') else {}
for k in ('dlinear','mlp','patchtst','bolt'):
    dd=sorted(q[1] for q in LW if q[0]==k)
    if dd: ax2.plot(dd,[LW[(k,d)].mean() for d in dd],color=FC[k],marker=MK[k],ms=3.8,mec='w',mew=.4,lw=.9)
ax2.set_xscale('log',base=2);ax2.set_xlim(.92,62);ax.set_xlim(.92,62);ax2.set_xticks([1,2,4,7,14,28,56]);ax2.set_xticklabels([1,2,4,7,14,28,56]);ax2.minorticks_off();ax2.set_ylim(0,1);ax2.set_xlabel('days of releases  D',labelpad=1.5);ax2.set_ylabel('unresolved share');grid(ax2);ax2.text(1.15,.1,'floor: 6 / (D + 6)',color=mix(BRICK,'#000000',.05),fontsize=8.2,fontweight='semibold');h_,l_=ax.get_legend_handles_labels();h_,l_=zip(*[(h,l) for h,l in zip(h_,l_) if l in('DLinear','PatchTST')]);ax2.legend(h_,l_,loc='upper right',ncols=1,bbox_to_anchor=(1.03,1.04),borderaxespad=0,labelspacing=.12,handlelength=1.6);ax2.text(60,.66,'Chronos-Bolt',color=PLUM,fontsize=8,ha='right',fontweight='semibold');ax2.text(60,.405,'MLP',color=mix(TEAL,'#000000',.15),fontsize=8,ha='right',fontweight='semibold');ax.text(2.35,.402,'TTM',color=mix(OCHRE,'#000000',.25),fontsize=8,ha='left',fontweight='semibold');ax.text(60,.325,'inverter',color=SLATE,fontsize=8,ha='right',fontweight='semibold');letter(ax2,'d',dx=-22,dy=-4)
boxcheck(fig);save(fig,'fig2_leak')
