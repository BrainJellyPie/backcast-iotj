import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,matplotlib.patheffects as pe
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap as LSC,to_rgb,to_rgba
from matplotlib.collections import LineCollection,PolyCollection
from matplotlib.patches import FancyBboxPatch,Rectangle,Circle,Polygon,FancyArrowPatch,PathPatch,Ellipse,Wedge,Arc
from matplotlib.path import Path
import glob,json,pickle,os
for p in glob.glob('/usr/share/fonts/opentype/inter/Inter-*.otf'): fm.fontManager.addfont(p)
NAVY,BRICK,OCHRE,SAGE,PLUM,SLATE,TEAL,INK='#27476E','#A63D40','#C58B2A','#5E8C61','#6D4C7D','#5B6770','#3B7A83','#1E2530'
P_={'navy':'#E9EFF6','brick':'#F8EBEA','ochre':'#FBF2E0','sage':'#ECF3EB','plum':'#F1ECF4','slate':'#F1F3F5','teal':'#E6F1F2'}
def mix(a,b,t): a,b=np.array(to_rgb(a)),np.array(to_rgb(b));return tuple(a*(1-t)+b*t)
def ramp(c,n=256,lo=.06,dark=.25): return LSC.from_list('r',[mix('#FFFFFF',c,lo),mix('#FFFFFF',c,.55),c,mix(c,'#000000',dark)],N=n)
HEAT=LSC.from_list('heat',['#F7F4EC','#E9D9B0','#D9A94F','#B9603B','#8A2F3A','#4A1E33'])                    # parchment to oxblood
BLUE=LSC.from_list('blue',['#F5F8FB','#C9D8E8','#8FB0CD','#4F7BA6','#27476E','#152A45'])
DIV=LSC.from_list('div',['#27476E','#7FA0C2','#E3EAF1','#FAF8F3','#F0D9CF','#C97F6E','#A63D40'])
plt.rcParams.update({'font.family':'Inter','font.size':8.4,'axes.titlesize':8.8,'axes.titleweight':'semibold','axes.titlelocation':'left','axes.labelsize':8.4,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#4A525C','axes.linewidth':.7,'xtick.color':'#333A44','ytick.color':'#333A44','xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.4,'ytick.major.size':2.4,'xtick.major.pad':2,'ytick.major.pad':2,'axes.labelpad':2.2,'axes.labelcolor':INK,'text.color':INK,'legend.frameon':False,'legend.handlelength':1.4,'legend.handletextpad':.45,'legend.columnspacing':1.0,'legend.labelspacing':.25,'savefig.dpi':400,'figure.dpi':110,'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'custom','mathtext.rm':'Inter','mathtext.it':'Inter:italic','mathtext.bf':'Inter:bold','axes.unicode_minus':True})
W=7.16
def letter(ax,s,dx=-4,dy=3,**k): ax.annotate(s,(0,1),xycoords='axes fraction',xytext=(dx,dy),textcoords='offset points',fontsize=9.6,fontweight='bold',ha='right',va='bottom',color=INK,**k)
def save(fig,name,cap=None):
    fig.savefig(f'{name}.pdf');fig.savefig(f'{name}.png',dpi=400)
    if cap: open(f'{name}.txt','w').write(cap.strip()+'\n')
    w,h=fig.get_size_inches();print(name,'%.2f x %.2f in, ratio %.2f'%(w,h,w/h))
def grid(ax,a='y'): ax.grid(axis=a,color='#E4E7EB',lw=.5);ax.set_axisbelow(True)
def boxcheck(fig):
    """overlapping or clipped text, measured on the rendered figure"""
    fig.canvas.draw();r=fig.canvas.get_renderer();T=[t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()];B=[(t,t.get_window_extent(r)) for t in T];W_,H_=fig.canvas.get_width_height();bad=[]
    for i,(t,b) in enumerate(B):
        if b.x0<-1 or b.y0<-1 or b.x1>W_+1 or b.y1>H_+1: bad.append(('OUT',t.get_text()[:30]))
        for u,c in B[i+1:]:
            ox=min(b.x1,c.x1)-max(b.x0,c.x0);oy=min(b.y1,c.y1)-max(b.y0,c.y0)
            if ox>1.2 and oy>1.2: bad.append((t.get_text()[:28],u.get_text()[:28],round(ox,1),round(oy,1)))
    sz=[t.get_fontsize() for t in T];print('text',len(T),'size %.1f-%.1f'%(min(sz),max(sz)),'problems',bad[:20]);return bad
