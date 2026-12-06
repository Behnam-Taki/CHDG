"""Rebuild Figures 1 and 2, a sampling schematic and an analytical Gaussian KL contour."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.optimize import brentq

out = Path(__file__).resolve().parents[1] / 'figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans',
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig, ax=plt.subplots(figsize=(8.8,3.75))
fig.subplots_adjust(left=.015,right=.985,bottom=.028,top=.98)
ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
ink='#1d303d'; muted='#465865'; edge='#557688'
def box(x,y,w,h,first,second,color='#f1f6f8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.002,rounding_size=.012',
                 edgecolor=edge,facecolor=color,linewidth=1.05))
    ax.text(x+w/2,y+h*.63,first,ha='center',va='center',color=ink,fontsize=12,fontweight='semibold')
    ax.text(x+w/2,y+h*.30,second,ha='center',va='center',color=muted,fontsize=11)
def arrow(a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,
                                color=edge,lw=1.2,shrinkA=2,shrinkB=2))
ax.text(.013,.974,'Document structure',ha='left',va='top',fontsize=14,weight='bold',color=ink)
top=.68; h=.175; xs=[.015,.374,.733]; w=.252
for x,first,second in zip(xs,['Document','Each paragraph','Each sentence'],
              ['Draw paragraph count','Draw sentence count','Draw token count '+r'$L$']):
    box(x,top,w,h,first,second)
for i in range(2):arrow((xs[i]+w,top+h/2),(xs[i+1],top+h/2))
ax.plot([.015,.985],[.61,.61],color='#d0d9df',lw=.8)
ax.text(.013,.565,'At each of the '+r'$L$'+' token positions',ha='left',va='top',fontsize=14,
        weight='bold',color=ink)
box(.015,.255,.325,.14,'Part-of-speech state '+r'$z$','From the sentence chain')
box(.015,.04,.325,.14,'Lexical bank '+r'$m$','From leaf-specific weights')
box(.555,.116,.43,.19,'Draw the token '+r'$W_t$',
    'From the stored distribution '+r'$F_{m,z}$',color='#eef5f1')
arrow((.340,.325),(.555,.237))
arrow((.340,.11),(.555,.182))
fig.savefig(out/'symbolic_observation.pdf',metadata={'Title':'Sampling a symbolic document'})
plt.close(fig)

fig,ax=plt.subplots(figsize=(6.8,3.62)); fig.subplots_adjust(left=.13,bottom=.18,top=.96,right=.98)
mu,vp,tau=2.,1.,.25
phi=lambda r: .5*(np.log(r)+1/r-1)-tau
lo=brentq(phi,.001,1.); hi=brentq(phi,1.,30.)
theta=np.linspace(0,np.pi,650)
v=lo+(hi-lo)*(1-np.cos(theta))/2
offset=np.sqrt(np.maximum(0.,v*(1+2*tau-np.log(v/vp))-vp))
ax.grid(axis='both',color='#e0e6e7',ls=':',lw=.8)
ax.axhline(mu,color='#86929a',ls='--',lw=.9)
ax.plot(v,mu+offset,color='#1c627f',lw=2.15,label='Upper mean branch')
ax.plot(v,mu-offset,color='#a04a30',lw=2.1,ls='-.',label='Lower mean branch')
ax.scatter([vp],[mu],marker='x',s=44,color='#333f46',linewidth=1.5,zorder=5,label='Parent parameters')
ax.set(xlabel=r'Child variance $v_q$',ylabel=r'Child mean $\mu_q$')
ax.legend(loc='upper left',ncol=1,fontsize=8.2,frameon=False,borderaxespad=.2, labelspacing=.32)
# Put legend outside the domain of the two analytic branches.
ax.set_ylim(mu-offset.max()-.15,mu+offset.max()+.65)
ax.tick_params(labelsize=9)
fig.savefig(out/'gaussian_constraint.pdf',metadata={'Title':'Gaussian parent-to-child KL constraint'})
plt.close(fig)
