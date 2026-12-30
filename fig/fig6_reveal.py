from lib import *
import sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from collect import *;from reveal import *
from sklearn.metrics import precision_recall_curve
FC={'dlinear':NAVY,'mlp':TEAL,'patchtst':SAGE,'ttm':OCHRE,'bolt':PLUM};MK={'dlinear':'o','mlp':'D','patchtst':'s','ttm':'^','bolt':'v'};O={f:load('lcl',0,f) for f in FO};O={f:o for f,o in O.items() if 'BackCast' in o};nd=lambda o:np.concatenate([np.repeat(o['_pub'][:,:1,0],6,1),o['_pub'][:,:,0]],1).reshape(len(o['_truth']),-1)
def lt(ax,s,dx=-26,dy=-7): ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',fontsize=9.6,fontweight='bold')
fig=plt.figure(figsize=(W,2.62));o=O['dlinear'];h=39;t=o['_truth'][h].reshape(-1,24);r=o['BackCast']['rec'][h].reshape(-1,24);p=np.concatenate([np.full((7,24),np.nan),o['_pub'][h,:27,0]]);vm=np.quantile(t,.985)
x0=.057
for j,(nm,Z,c) in enumerate((('private',t,INK),('published',p,INK),('recovered',r,BRICK))):
    ax=fig.add_axes([x0+j*.112,.235,.104,.67]);im=ax.imshow(Z,cmap=HEAT,vmin=0,vmax=vm,aspect='auto',interpolation='nearest',extent=(0,24,34,0));ax.set_facecolor('#EEF0F2');[s.set_visible(True) for s in ax.spines.values()];ax.set_title(nm,color=c,pad=3);ax.set_xticks([0,12]);ax.set_xticklabels(['0','12']);ax.set_yticks([.5,13.5,27.5] if j==0 else [])
    if j==0: ax.set_yticklabels(['1','14','28']);ax.set_ylabel('day',labelpad=0);lt(ax,'a',dx=-22,dy=5)
    if j==1: ax.set_xlabel('hour of day',labelpad=1)
    if j!=1: ax.add_patch(Rectangle((.4,4.05),23.2,7.9,fc='none',ec=NAVY if j==0 else BRICK,lw=1.3,zorder=5));ax.text(12,8,'away',ha='center',va='center',fontsize=8.8,fontweight='bold',color=NAVY if j==0 else BRICK)
# (b) actual against inferred peak hour
T=facts(o['_truth'])['peak'].ravel();A=facts(o['BackCast']['rec'])['peak'].ravel();B_=facts(nd(o))['peak'].ravel()
for j,(v,nm,c) in enumerate(((B_,'published',INK),(A,'recovered',BRICK))):
    ax=fig.add_axes([.452+j*.121,.235,.112,.67]);M=np.histogram2d(v,T,bins=[np.arange(25)]*2)[0];M=M/np.maximum(M.sum(0,keepdims=True),1);ax.imshow(M,origin='lower',cmap=BLUE,vmin=0,vmax=.8,aspect='auto',extent=(0,24,0,24),interpolation='nearest');[q.set_visible(True) for q in ax.spines.values()];ax.set_title(nm,color=c,pad=3);ax.set_xticks([0,12]);ax.set_xticklabels(['0','12']);ax.set_yticks([0,6,12,18] if j==0 else []);ax.text(1.2,22.6,f'{(v==T).mean()*100:.0f}% exact',ha='left',va='top',fontsize=8.2,fontweight='semibold',color=c,bbox=dict(fc='#F5F8FB',ec='none',pad=1))
    if j==0: ax.set_ylabel('inferred peak hour',labelpad=1);lt(ax,'b',dx=-27,dy=5);ax.set_xlabel('actual peak hour',labelpad=1);ax.xaxis.set_label_coords(1.04,-.115)
# (c) high-load events
ax=fig.add_axes([.744,.235,.108,.67]);E=lambda x,r:(facts(x)['event'].ravel(),(r/x.mean(1,keepdims=True)).ravel())
for f in O: y,s=E(O[f]['_truth'],O[f]['BackCast']['rec']);a,b,_=precision_recall_curve(y,s);k=np.linspace(0,len(a)-1,400).astype(int);ax.plot(b[k],a[k],color=FC[f],lw=1.4)
y,s=E(o['_truth'],nd(o));a,b,_=precision_recall_curve(y,s);ax.plot(b[::200],a[::200],color=SLATE,lw=1.2,ls=(0,(3,1.3)));ax.text(.05,.135,'published',color=mix(OCHRE,'#000000',.2),fontsize=8,fontweight='semibold') if False else None
ax.set_xlim(0,1.02);ax.set_ylim(0,1.03);ax.set_xticks([0,.5,1]);ax.set_xticklabels(['0','.5','1']);ax.set_yticks([0,.5,1]);ax.set_yticklabels(['0','.5','1']);ax.set_xlabel('recall',labelpad=1);ax.set_ylabel('precision',labelpad=1);grid(ax,'both');ax.set_title('high load',pad=3);lt(ax,'c',dx=-22,dy=5)
# (d) five facts
ax=fig.add_axes([.908,.235,.086,.67]);F=[('peak_exact','peak\nhour'),('event_ap','high\nload'),('away_ap','away\ndays'),('wake_corr','wake-\nup')];
for i,(k,nm) in enumerate(F):
    v={f:float(np.mean(measure(O[f]['_truth'],O[f]['BackCast']['rec'])[k])) for f in O};q=float(np.mean(measure(o['_truth'],nd(o))[k]));ax.plot([q,max(v.values())],[i,i],color='#C6CBD1',lw=1.6,zorder=1);ax.scatter(q,i,s=24,fc='w',ec=SLATE,lw=1.2,zorder=3)
    for f in O: ax.scatter(v[f],i,s=20,marker=MK[f],color=FC[f],ec='w',lw=.4,zorder=4)
ax.set_yticks(range(4));ax.set_yticklabels([n for _,n in F],linespacing=.92);ax.invert_yaxis();ax.set_ylim(3.5,-.5);ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.set_xlim(.2,1.02);ax.set_xticks([.4,.7,1]);ax.set_xticklabels(['.4','.7','1']);ax.set_xlabel('score',labelpad=1);grid(ax,'x');lt(ax,'d',dx=-32,dy=5)
from matplotlib.lines import Line2D
H=[Line2D([],[],color=SLATE,lw=1.2,ls=(0,(3,1.3)),marker='o',mfc='w',mec=SLATE,mew=1.2,ms=5)]+[Line2D([],[],color=FC[f],lw=1.5,marker=MK[f],ms=4.8,mec='w',mew=.4) for f in O]
fig.legend(H,['reading the published forecast']+['BackCast on '+FN[f] if i==0 else FN[f] for i,f in enumerate(O)],loc='lower center',ncols=6,bbox_to_anchor=(.5,-.012),columnspacing=1.5,handlelength=2)
boxcheck(fig);save(fig,'fig6_reveal')
