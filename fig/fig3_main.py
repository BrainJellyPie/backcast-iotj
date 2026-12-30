from lib import *
import sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from collect import *
M={f:main('lcl',f) for f in FO};SH={'Per-window (DLG)':'Per-window (DLG)','Per-window + learned start':'Per-window + start','BackCast':'BackCast','Mean profile':'Mean release','Same-day forecast':'Same-day release','Next-day forecast':'Next-day release'}
A=np.array([[M[f][0].get(m,{'nmae':np.array([np.nan])})['nmae'].mean() if M[f][1] else np.nan for f in FO] for m in B+[OURS]]);o=np.r_[np.argsort(-np.nanmean(A[:-1],1)),len(B)];A=A[o];nm=[(B+[OURS])[i] for i in o]
fig=plt.figure(figsize=(W,2.95));cm=LSC.from_list('t',['#8A2F3A','#B9603B','#D9A94F','#EFE3C2','#E3EAF1','#A9BFD5','#7494B8'])
ax=fig.add_axes([.158,.075,.352,.915]);n=len(nm);im=ax.imshow(A,cmap=cm,vmin=.1,vmax=.46,aspect='auto')
for i in range(n):
    for j in range(5):
        if np.isfinite(A[i,j]): r,g,b,_=cm((A[i,j]-.1)/.36);ax.text(j,i+.02,f'{A[i,j]:.3f}',ha='center',va='center',fontsize=7.8,fontweight='bold' if i==n-1 else 'regular',color='w' if .3*r+.59*g+.11*b<.52 else INK)
ax.set_xticks(range(5));ax.set_xticklabels([FN[f].replace('Chronos-Bolt','Chr.-Bolt') for f in FO]);ax.set_yticks(range(n));ax.set_yticklabels([SH.get(k,k) for k in nm]);ax.tick_params(length=0);[s.set_visible(False) for s in ax.spines.values()]
[ax.axhline(i-.5,color='w',lw=1) for i in range(1,n)];[ax.axvline(j-.5,color='w',lw=1.6) for j in range(1,5)];ax.add_patch(Rectangle((-.5,n-1.5),5,1,fc='none',ec=BRICK,lw=1.6,clip_on=False,zorder=6));t=ax.get_yticklabels()[-1];t.set_color(BRICK);t.set_fontweight('bold');ax.annotate('a',(0,1),xycoords='axes fraction',xytext=(-80,-9),textcoords='offset points',fontsize=9.6,fontweight='bold')
# (b) home by home
ax=fig.add_axes([.558,.115,.218,.845]);rng=np.random.default_rng(0)
from scipy.stats import gaussian_kde
for j,f in enumerate(FO):
    m,k=M[f]
    if not k: continue
    s=stats(m);b=min(s,key=lambda q:s[q]['nmae']);y=len(FO)-1-j
    for v,c,sg,h in ((m[b]['nmae'],SLATE,1,.40),(m[OURS]['nmae'],BRICK,-1,.40)):
        g=np.linspace(0,.75,300);d=gaussian_kde(v,.28)(g);d=d/d.max()*h;ax.fill_between(g,y,y+sg*d,color=c,alpha=.32,lw=0);ax.plot(g,y+sg*d,color=c,lw=.9);q=np.median(v);ax.plot([q,q],[y,y+sg*np.interp(q,g,d)],color=c,lw=1.3);ax.scatter(v,y+sg*(.045+.07*rng.random(len(v))),s=1.1,color=c,alpha=.55,lw=0)
    ax.axhline(y,color='#C6CBD1',lw=.5,zorder=0);ax.text(.755,y+.27,f'{int(round(s[b]["win"]*len(m[OURS]["nmae"])))}/{len(m[OURS]["nmae"])}',ha='right',va='center',fontsize=8,fontweight='semibold',color=BRICK)
ax.set_xlim(0,.76);ax.set_ylim(-.52,4.55);ax.set_yticks([4,3,2,1,0]);ax.set_yticklabels(['DLinear','MLP','PatchTST','TTM','Chr.-Bolt'],rotation=90,va='center',ha='center');ax.tick_params(axis='y',length=0,pad=7);ax.spines['left'].set_visible(False);ax.set_xlabel('NMAE of one home',labelpad=1);ax.set_xticks([0,.2,.4,.6]);grid(ax,'x');ax.annotate('b',(0,1),xycoords='axes fraction',xytext=(-22,-6),textcoords='offset points',fontsize=9.6,fontweight='bold')
# (c) five countries
ax=fig.add_axes([.832,.115,.162,.845]);yy=0;tk=[]
for i,ds in enumerate(DS):
    for f,mk in(('dlinear','o'),('ttm','^')):
        m,k=main(ds,f)
        if not k: yy+=1;continue
        s=stats(m);b=min(s,key=lambda q:s[q]['nmae']);v=(m[OURS]['nmae'].mean(),s[b]['nmae'],m['Next-day forecast']['nmae'].mean());ax.plot([v[0],v[2]],[yy,yy],color='#C6CBD1',lw=1.6,zorder=1,solid_capstyle='round');ax.scatter(v[2],yy,s=20,marker=mk,fc='w',ec=OCHRE,lw=1.1,zorder=3);ax.scatter(v[1],yy,s=22,marker=mk,color=SLATE,ec='w',lw=.4,zorder=3);ax.scatter(v[0],yy,s=30,marker=mk,color=BRICK,ec='w',lw=.4,zorder=4);yy+=1
    tk.append(yy-1.5);yy+=.75
ax.set_ylim(yy-.55,-1.55);ax.text(.0,-1.0,'BackCast',color=BRICK,fontsize=7.8,fontweight='semibold',ha='left',va='center');ax.text(.62,-1.0,'best other',color=SLATE,fontsize=7.8,fontweight='semibold',ha='right',va='center');ax.set_yticks(tk);ax.set_yticklabels(['UK','Spain','Switz.','Norway','Denmark'],rotation=90,va='center',ha='center');ax.tick_params(axis='y',length=0,pad=5);ax.spines['left'].set_visible(False);ax.set_xlabel('mean NMAE',labelpad=1);ax.set_xlim(-.0,.62);ax.set_xticks([0,.2,.4,.6]);grid(ax,'x');ax.annotate('c',(0,1),xycoords='axes fraction',xytext=(-20,-6),textcoords='offset points',fontsize=9.6,fontweight='bold')
boxcheck(fig);save(fig,'fig3_main')
