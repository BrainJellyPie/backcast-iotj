from lib import *
rng=np.random.default_rng(4);HW,HH=716,300
fig=plt.figure(figsize=(W,W*HH/HW));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,HW);ax.set_ylim(0,HH);ax.axis('off')
COL={'navy':NAVY,'brick':BRICK,'ochre':OCHRE,'sage':SAGE,'plum':PLUM,'slate':SLATE,'teal':TEAL}
def grad(x,y,w,h,c0,c1,r=5,z=2,vertical=True):
    p=FancyBboxPatch((x+r,y+r),w-2*r,h-2*r,boxstyle=f'round,pad={r},rounding_size={r}',fc='none',ec='none',zorder=z);ax.add_patch(p);g=np.linspace(0,1,64);g=np.repeat(g[:,None] if vertical else g[None],2,1 if vertical else 0)
    im=ax.imshow(g,extent=(x,x+w,y,y+h),cmap=LSC.from_list('g',[c0,c1]),aspect='auto',zorder=z,origin='lower',interpolation='bicubic');im.set_clip_path(p);return p
def region(x,y,w,h,k,title,tx=None):
    for d,a in ((2.4,.05),(1.4,.07)): ax.add_patch(FancyBboxPatch((x+6+d,y+6-d),w-12,h-12,boxstyle='round,pad=6,rounding_size=7',fc='#1E2530',ec='none',alpha=a,zorder=.5))
    grad(x,y,w,h,mix('#FFFFFF',COL[k],.045),mix('#FFFFFF',COL[k],.12),r=7,z=1);ax.add_patch(FancyBboxPatch((x+6,y+6),w-12,h-12,boxstyle='round,pad=6,rounding_size=7',fc='none',ec=COL[k],lw=.9,zorder=1.5))
    ax.text(x+8 if tx is None else tx,y+h-10,title,fontsize=8.6,fontweight='bold',color=mix(COL[k],'#000000',.15),va='center',zorder=9)
def card(x,y,w,h,k,lw=.7,z=3): ax.add_patch(FancyBboxPatch((x+3,y+3),w-6,h-6,boxstyle='round,pad=3,rounding_size=3.5',fc='#FFFFFF',ec=mix(COL[k],'#FFFFFF',.25),lw=lw,zorder=z))
def tx(x,y,s,sz=7.6,c=INK,w='medium',ha='center',va='center',z=10,**k): return ax.text(x,y,s,fontsize=sz,color=c,fontweight=w,ha=ha,va=va,zorder=z,**k)
def arrow(pts,c=INK,lw=1.1,ls='-',z=6,head=5.2,r=5):
    """orthogonal connector with rounded corners"""
    P=[np.array(p,float) for p in pts];v=[P[0]];cd=[Path.MOVETO]
    for a,b,d in zip(P[:-2],P[1:-1],P[2:]):
        q1=b-(b-a)/np.linalg.norm(b-a)*min(r,np.linalg.norm(b-a)/2);q2=b+(d-b)/np.linalg.norm(d-b)*min(r,np.linalg.norm(d-b)/2);v+=[q1,b,q2];cd+=[Path.LINETO,Path.CURVE3,Path.CURVE3]
    e=P[-1];u=(e-P[-2])/np.linalg.norm(e-P[-2]);v.append(e-u*head*.75);cd.append(Path.LINETO);ax.add_patch(PathPatch(Path(v,cd),fc='none',ec='#FFFFFF',lw=lw+1.8,zorder=z-.1,capstyle='butt'));ax.add_patch(PathPatch(Path(v,cd),fc='none',ec=c,lw=lw,ls=ls,zorder=z,capstyle='butt'))
    n=np.array([-u[1],u[0]]);ax.add_patch(Polygon([e,e-u*head+n*head*.42,e-u*head*.78,e-u*head-n*head*.42],fc=c,ec='none',zorder=z+.1))
def node(x,y,r,c,s=None,sz=8,z=7,fc=None): ax.add_patch(Circle((x,y),r,fc=fc or mix('#FFFFFF',c,.14),ec=c,lw=.9,zorder=z)); (tx(x,y-.2,s,sz,c=mix(c,'#000000',.2),w='bold',z=z+1) if s else None)
def curve(x,y,w,h,v,c,lw=1.1,z=5,fill=None,**k): X=np.linspace(x,x+w,len(v));Y=y+np.asarray(v)*h;ax.plot(X,Y,color=c,lw=lw,zorder=z,solid_capstyle='round',**k); (ax.fill_between(X,y,Y,color=fill,lw=0,zorder=z-.5) if fill else None);return X,Y
def heat(M,x,y,w,h,cm,z=4,ec=None,**k): ax.imshow(M,extent=(x,x+w,y,y+h),cmap=cm,aspect='auto',zorder=z,interpolation='nearest',**k);ax.add_patch(Rectangle((x,y),w,h,fc='none',ec=ec or '#8B939D',lw=.5,zorder=z+.1))
def day(seed,n=48,base=.16):
    r=np.random.default_rng(seed);t=np.linspace(0,24,n);v=base+.35*np.exp(-(t-7.6-r.normal()*.5)**2/1.6)*r.uniform(.5,1.1)+.72*np.exp(-(t-19.3-r.normal()*.7)**2/4)*r.uniform(.6,1.1)+.05*np.sin(t*1.7+r.uniform(0,6))+.03*r.normal(size=n);
    if r.uniform()<.4: v+=.4*np.exp(-(t-13-r.normal())**2/.5)
    return np.clip(v,.04,1.15)
# ------------------------------------------------------------------ A. on the device
TOP=290
region(4,4,172,TOP-4,'navy','On the household device')
card(11,221,158,48,'navy');tx(16,261,'private history  x',7.8,NAVY,'semibold',ha='left');H=np.concatenate([day(k,24) for k in range(9)]);X,Y=curve(16,225,148,28,H/1.2,NAVY,.9);im=ax.imshow(np.linspace(0,1,64)[:,None],extent=(16,164,225,255),cmap=LSC.from_list('a',[mix('#FFFFFF',NAVY,.08),mix('#FFFFFF',NAVY,.6)]),aspect='auto',zorder=4.2,origin='lower');cp=Polygon(np.c_[np.r_[X,X[::-1]],np.r_[Y,np.full(len(X),225)]],fc='none',ec='none');ax.add_patch(cp);im.set_clip_path(cp)
ax.add_patch(FancyBboxPatch((153.5,256.5),8,5.6,boxstyle='round,pad=0,rounding_size=1',fc=OCHRE,ec='none',zorder=8));ax.add_patch(Arc((157.5,262),5,7,theta1=0,theta2=180,ec=OCHRE,lw=1.2,zorder=8))
card(11,147,158,67,'navy');tx(16,206.5,'sliding windows',7.8,NAVY,'semibold',ha='left');wc=[mix(NAVY,TEAL,t) for t in np.linspace(0,1,6)];u=148/13.
for k in range(6):
    yb=191.5-k*7.8;xa=16+k*u;im=ax.imshow(np.linspace(0,1,32)[None],extent=(xa,xa+7*u,yb,yb+5.6),cmap=LSC.from_list('w',[mix('#FFFFFF',wc[k],.35),wc[k]]),aspect='auto',zorder=4);ax.add_patch(Rectangle((xa+7*u+.8,yb),u-1.2,5.6,fc=BRICK,ec='none',zorder=4))
ax.add_patch(Rectangle((16+5.05*u,150),u*.9,48.6,fc=OCHRE,alpha=.42,ec=OCHRE,lw=.7,zorder=5))
card(11,91,158,49,'plum');tx(16,132,'forecaster  f',7.8,PLUM,'semibold',ha='left');L=[(84,4),(101,6),(118,6),(135,3)];pos=[[(x,115.5+(i-(n-1)/2)*6.6) for i in range(n)] for x,n in L]
for a,b in zip(pos[:-1],pos[1:]): ax.add_collection(LineCollection([(p,q) for p in a for q in b],colors=[to_rgba(PLUM,.10+.4*rng.random()) for _ in range(len(a)*len(b))],lw=.45,zorder=4))
for l,cc in zip(pos,(NAVY,PLUM,PLUM,BRICK)): [ax.add_patch(Circle(p,2.05,fc=mix('#FFFFFF',cc,.55),ec=cc,lw=.6,zorder=5)) for p in l]
tx(16,116.5,'fixed',7.4,SLATE,'regular',ha='left');tx(16,104,'weights',7.4,SLATE,'regular',ha='left');curve(141,109,23,13,day(3,30)/1.15,BRICK,1.1)
card(11,11,158,73,'brick');tx(16,76.5,'published forecasts',7.8,BRICK,'semibold',ha='left')
for k in range(5):
    xx,yy=16+k*28.6,16+(4-k)*3.0;ax.add_patch(FancyBboxPatch((xx,yy),33,37,boxstyle='round,pad=0,rounding_size=2',fc='#FFFFFF',ec=mix(BRICK,'#FFFFFF',.3),lw=.7,zorder=4+k*.2));v=day(40+k,30)*.62+.1;Xc=np.linspace(xx+2.5,xx+30.5,30);ax.fill_between(Xc,yy+3,yy+3+v*27,color=mix('#FFFFFF',BRICK,.22),lw=0,zorder=4.05+k*.2);ax.plot(Xc,yy+3+v*27,color=BRICK,lw=1.,zorder=4.1+k*.2);tx(xx+3.2,yy+31,('1','2','3','…','D')[k],7.4,SLATE,'semibold',ha='left',z=4.15+k*.2)
arrow([(90,221),(90,214.4)],NAVY);arrow([(90,147),(90,140.4)],NAVY);arrow([(90,91),(90,84.4)],PLUM)
# ------------------------------------------------------------------ B. joint smoothing
region(190,116,262,TOP-116,'ochre','Joint smoothing')
card(197,206,70,64,'slate');tx(232,262,'prior  P',7.6,SLATE,'semibold');curve(202,237,60,17,day(2,40)/1.15,SLATE,1.1,fill=mix('#FFFFFF',SLATE,.2));i=np.arange(18);C=np.exp(-np.abs(i[:,None]-i[None])/2.2)+.45*np.exp(-np.abs(np.abs(i[:,None]-i[None])-7)/1.1);heat(C,202,210.5,60,22,BLUE)
card(274,206,82,64,'plum');tx(315,262,'Jacobian  J',7.6,PLUM,'semibold');D=6
for d in range(D):
    for l in range(5): ax.add_patch(Rectangle((280+(d+l)*6.95,248.2-d*6.9),6.2,6.0,fc=mix('#FFFFFF',PLUM,.15+.85*(l/4)**1.3),ec='#FFFFFF',lw=.3,zorder=4))
ax.add_patch(Rectangle((279,212.2),71,43.2,fc='none',ec='#8B939D',lw=.5,zorder=4.5))
card(363,206,82,64,'ochre');tx(404,262,'one system',7.6,mix(OCHRE,'#000000',.12),'semibold');n=22;M=np.maximum(0,1-np.abs(np.subtract.outer(np.arange(n),np.arange(n)))/8.)**1.2;M=M*(1+.25*rng.random((n,n)));M=(M+M.T)/2;M[M<.02]=np.nan;heat(M,369,211.5,44,44,HEAT);ax.imshow(rng.random((14,1)),extent=(417,423,211.5,255.5),cmap=HEAT,vmax=1.4,aspect='auto',zorder=4);ax.add_patch(Rectangle((417,211.5),6,44,fc='none',ec='#8B939D',lw=.5,zorder=4.5));tx(428.7,233.5,'=',8.6,SLATE,'bold');ax.imshow(rng.random((14,1)),extent=(434,440,211.5,255.5),cmap=BLUE,vmax=1.2,aspect='auto',zorder=4);ax.add_patch(Rectangle((434,211.5),6,44,fc='none',ec='#8B939D',lw=.5,zorder=4.5))
node(216,167,9.5,BRICK,'−',10);tx(216,184,'misfit',7.6,BRICK,'semibold');card(240,123,66,72,'ochre');tx(273,187.5,'annealing',7.6,mix(OCHRE,'#000000',.12),'semibold')
for k in range(5):
    s_=[13.5,9.5,6.4,3.9,2.1][k];xx=np.linspace(-26,26,80);yy=np.exp(-xx**2/2/s_**2);ax.fill_between(273+xx,127+k*8.6,127+k*8.6+yy*(8+k*2.2),color=mix('#FFFFFF',OCHRE,.18+.17*k),lw=0,zorder=4+.1*(5-k));ax.plot(273+xx,127+k*8.6+yy*(8+k*2.2),color=mix(OCHRE,'#000000',.12),lw=.7,zorder=4.05+.1*(5-k))
for o_ in (4.4,2.2): ax.add_patch(FancyBboxPatch((322+o_,126-o_),120-6,72-6,boxstyle='round,pad=3,rounding_size=3.5',fc='#FFFFFF',ec=mix(TEAL,'#FFFFFF',.5),lw=.6,zorder=2.9-o_*.05))
card(319,123,120,72,'teal');tx(379,187.5,'estimate and spread',7.6,TEAL,'semibold');v=np.concatenate([day(k+20,26) for k in range(4)]);v=np.convolve(np.r_[v[:2],v,v[-2:]],np.ones(5)/5,'valid');sd=.10+.10*np.abs(np.sin(np.linspace(0,9,len(v))))*np.linspace(1.3,.6,len(v));XX=np.linspace(324.5,433.5,len(v))
for q_,a_ in ((2.,.16),(1.3,.22),(.7,.3)): ax.fill_between(XX,127.5+np.clip(v-q_*sd,0,2)*43,127.5+np.clip(v+q_*sd,0,1.25)*43,color=TEAL,alpha=a_,lw=0,zorder=4)
ax.plot(XX,127.5+v*43,color=mix(TEAL,'#000000',.2),lw=1.2,zorder=5)
arrow([(232,206),(232,201.8),(391,201.8),(391,206)],SLATE,1.0,r=3);arrow([(356,234),(363,234)],PLUM,1.)
arrow([(225.7,167),(240,167)],BRICK);arrow([(306,159),(319,159)],OCHRE);arrow([(428,206),(428,195.4)],OCHRE)
# ------------------------------------------------------------------ C. refiner
region(466,116,152,TOP-116,'sage','Shared refiner')
for k,(s_,c) in enumerate((('estimate',TEAL),('spread',TEAL),('prior',SLATE),('releases',BRICK))):
    y=257.5-k*19;card(472,y-6.8,46,14,'sage');tx(495,y+.2,s_,7.3,c,'semibold')
lay=[535,552.5,570,587.5];ys=np.linspace(200,262,9)
for a,dil in zip(range(3),(1,2,4)):
    for i in range(9):
        for o in (-dil,0,dil):
            if 0<=i+o<9: ax.plot([lay[a],lay[a+1]],[ys[i+o],ys[i]],color=SAGE,lw=.5,alpha=.28 if i!=4 else .95,zorder=4 if i!=4 else 4.4)
for a in range(4):
    for i in range(9): ax.add_patch(Circle((lay[a],ys[i]),2.25,fc=mix('#FFFFFF',SAGE,.35 if not(a==3 and i==4) else 1),ec=mix(SAGE,'#000000',.1),lw=.55,zorder=5))
for a in range(3): ax.add_patch(PathPatch(Path([(lay[a],ys[-1]+2.4),(lay[a]+4,ys[-1]+8.5),(lay[a+1]-4,ys[-1]+8.5),(lay[a+1],ys[-1]+2.4)],[Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4]),fc='none',ec=OCHRE,lw=.9,zorder=5))
pass
for k in range(4): arrow([(518,257.5-k*19),(531.8,257.5-k*19)],mix(SAGE,'#000000',.1),.8,head=4)
card(472,123,140,57,'sage');tx(542,172.5,'new center and width',7.6,mix(SAGE,'#000000',.15),'semibold');xx=np.linspace(0,1,120);ga=lambda m,s:np.exp(-(xx-m)**2/2/s**2);Xg=478+xx*128
ax.fill_between(Xg,127,127+ga(.36,.17)*23,color=mix('#FFFFFF',TEAL,.35),lw=0,zorder=4);ax.plot(Xg,127+ga(.36,.17)*23,color=TEAL,lw=1.,zorder=4.1);ax.fill_between(Xg,127,127+ga(.62,.075)*38,color=SAGE,alpha=.38,lw=0,zorder=4.2);ax.plot(Xg,127+ga(.62,.075)*38,color=mix(SAGE,'#000000',.15),lw=1.2,zorder=4.3);arrow([(524,137),(555,137)],INK,1.,head=4.5)
arrow([(589.8,231),(604,231),(604,180.4)],SAGE)
arrow([(439,159),(459,159),(459,257.5),(472,257.5)],TEAL);arrow([(459,238.5),(472,238.5)],TEAL,r=0);arrow([(445,219.5),(472,219.5)],SLATE,.9,ls=(0,(3,1.6)),r=0)
# ------------------------------------------------------------------ D. second smoothing and output
region(638,116,74,TOP-116,'teal','Recovered',tx=644);card(644,208,62,62,'teal');tx(675,262,'smooth again',7.2,TEAL,'semibold') if False else tx(675,262,'smoothing',7.6,TEAL,'semibold')
for k,(w_,c) in enumerate(((24,.25),(16.5,.5),(9.5,.8))): ax.add_patch(Ellipse((675,232),w_*2,w_*1.35,angle=24,fc=mix('#FFFFFF',TEAL,c*.55),ec=TEAL,lw=.6,zorder=4+k*.1))
ax.add_patch(Circle((675,232),1.8,fc=BRICK,ec='none',zorder=6));ax.plot([653,662,668,675],[217,238,226.5,232],color=BRICK,lw=.9,marker='o',ms=1.8,zorder=5.5)
card(644,123,62,77,'teal');HM=np.stack([day(60+k,24) for k in range(12)]);heat(HM,649,128,52,56,HEAT,vmin=0,vmax=1.05);tx(675,192.3,'history  x̂',7.6,TEAL,'semibold')
arrow([(675,208),(675,200.4)],TEAL);arrow([(612,151),(631.5,151),(631.5,232),(644,232)],SAGE)
# ------------------------------------------------------------------ E. release guard
region(190,4,522,102,'brick','Guarded release');tx(705,95.8,'only a few numbers pass, and only what the past does not tell',7.6,mix(BRICK,'#000000',.1),'medium',ha='right')
card(197,11,82,67,'navy');tx(238,70.5,'public past',7.6,NAVY,'semibold')
for k in range(5):
    a=.25+.75*(k/4);xb=201+k*11.8;ax.add_patch(Rectangle((xb,16),9.6,17,fc=mix('#FFFFFF',NAVY,.12+.3*a),ec=NAVY,lw=.5,zorder=4));vv=day(80+k,14)*.75;ax.plot(np.linspace(xb+1.2,xb+8.4,14),17.5+vv*14,color=NAVY,lw=.7,zorder=5);ax.add_patch(PathPatch(Path([(xb+5,33.5),(xb+5,55),(258,62),(268,45)],[Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4]),fc='none',ec=mix('#FFFFFF',NAVY,.35+.6*a),lw=.5+1.0*a,zorder=4))
node(269,38.5,6.4,NAVY,'r',8)
node(305,45,9.5,BRICK,'−',10);tx(305,27.5,'surprise',7.6,BRICK,'semibold')
card(333,11,64,67,'plum');tx(365,70.5,'rotation',7.6,PLUM,'semibold');th=np.deg2rad(33);R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]);pt=(rng.normal(size=(170,2))*[9.5,3.4])@R.T;k_=(np.abs(pt[:,0])<27)&(np.abs(pt[:,1])<22);ax.scatter(365+pt[k_,0],39+pt[k_,1],s=1.8,color=PLUM,alpha=.5,lw=0,zorder=4)
for v_,l_ in ((R[:,0],25),(R[:,1],13)): arrow([(365,39),tuple(np.array([365,39])+v_*l_)],mix(PLUM,'#000000',.2),1.1,head=4.5)
card(405,11,84,67,'teal');tx(447,70.5,'keep a few',7.6,TEAL,'semibold');lam=np.array([46,37,30,24,19,15.5,12.5,10,7.6,5.6,4.2])
for k,l in enumerate(lam):
    xb=410+k*6.85;kp=k<3;ax.add_patch(Rectangle((xb,16),5.4,l,fc=BRICK if kp else mix('#FFFFFF',SLATE,.16),alpha=.9 if kp else 1,ec=mix(BRICK,'#000000',.2) if kp else mix('#FFFFFF',SLATE,.6),lw=.5,ls='-' if kp else (0,(1.5,1)),zorder=4))
ax.plot([429.9,429.9],[13.5,61],color=TEAL,lw=1.2,ls=(0,(2.4,1.3)),zorder=5);tx(459,47.5,'dropped',7.4,SLATE,'medium')
card(501,11,84,67,'ochre');tx(543,70.5,'hold for days',7.6,mix(OCHRE,'#000000',.12),'semibold')
for k in range(4):
    yy_=52.5-k*11.6
    for q_ in range(3): ax.add_patch(Circle((508.5+q_*6.6,yy_+3.8),2.3,fc=BRICK if k==0 else '#FFFFFF',ec=BRICK if k==0 else mix('#FFFFFF',BRICK,.45),lw=.6,zorder=5))
    vv=day(52,24)*1.15;xs_=np.linspace(531,579,24);ax.fill_between(xs_,yy_-1.6,yy_-1.6+vv*10,color=mix('#FFFFFF',BRICK,.42 if k==0 else .16),lw=0,zorder=4);ax.plot(xs_,yy_-1.6+vv*10,color=BRICK if k==0 else mix('#FFFFFF',BRICK,.55),lw=1. if k==0 else .7,zorder=4.2)
card(597,11,108,67,'brick');tx(651,70.5,'release  z',7.6,BRICK,'semibold');v=np.concatenate([day(41+k,30) for k in range(3)])*.62+.1;Xz=np.linspace(602,700,90);ax.plot(Xz,16+v*46,color=mix('#FFFFFF',BRICK,.55),lw=.9,ls=(0,(2.5,1.5)),zorder=4);z=np.tile(np.convolve(np.r_[v[:4],v[:30],v[26:30]],np.ones(9)/9,'valid')*.9+.05,3);ax.fill_between(Xz,15,16+z*46,color=mix('#FFFFFF',BRICK,.22),lw=0,zorder=3.9);ax.plot(Xz,16+z*46,color=BRICK,lw=1.4,zorder=5)
arrow([(275.6,40),(295.6,43.8)],NAVY);arrow([(314.7,45),(333,45)],BRICK);arrow([(397,45),(405,45)],PLUM);arrow([(489,45),(501,45)],TEAL);arrow([(585,45),(597,45)],OCHRE)
# ------------------------------------------------------------------ cross connections
arrow([(169,47.5),(184.6,47.5),(184.6,167),(206.3,167)],BRICK,1.3);arrow([(184.6,111),(454.8,111),(454.8,200.5),(472,200.5)],BRICK,1.,r=4);arrow([(184.6,84),(305,84),(305,54.8)],BRICK,1.,r=4)
arrow([(169,115),(179.6,115),(179.6,295.5),(338,295.5),(338,270.4)],PLUM,1.,ls=(0,(4,1.5)),r=4);arrow([(338,295.5),(625.2,295.5),(625.2,247),(644,247)],PLUM,1.,ls=(0,(4,1.5)),r=4)
arrow([(379,123),(379,119.4),(216,119.4),(216,157.2)],TEAL,1.,r=3)
arrow([(705,30),(709.2,30),(709.2,7.2),(238,7.2),(238,11)],NAVY,.9,ls=(0,(3,1.6)),r=2.5)
boxcheck(fig);save(fig,'fig1_method')
