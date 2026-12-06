"""Display relationship of document divergence to held-out classification on matched pairs."""
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'v7-document-kl'
M=HERE.parents[1]
sys.path.insert(0,str(DATA))
from run import count_adjustment
pairs=pd.read_csv(DATA/'pairs.csv').query('level > 0').copy()
rows=[]
for model,group in pairs.groupby('model'):
    info=json.loads((HERE.parent/f'outputs/rev14_screen/results/{model}/state.json').read_text())
    ids={leaf:i for i,leaf in enumerate(info['evaluated_leaves'])}
    with np.load(DATA/f'loglik_{model}.npz') as cache:
        scores,counts,rates=[cache[k] for k in ('scores','counts','rates')]
    assert scores.shape==(16,128,16)
    for row in group.itertuples():
        i,j=ids[row.i],ids[row.j]
        diffs=np.stack((scores[i,:,i]-scores[i,:,j],scores[j,:,j]-scores[j,:,i]))
        # Independent Monte Carlo groups for ordering pairs and estimating accuracy.
        adjustments=np.stack((count_adjustment(*counts[i].T,*rates[i],*rates[j])[0],
                              count_adjustment(*counts[j].T,*rates[j],*rates[i])[0]))
        fit=(diffs+adjustments)[:,:64]
        test=diffs[:,64:]
        rows.append((model,row.i,row.j,fit.mean(),((test>0)+0.5*(test==0)).mean(),row.classifier))
result=pd.DataFrame(rows,columns=['model','leaf_a','leaf_b','divergence','bayes','classifier'])
assert len(result)==960 and np.isfinite(result.divergence).all()
result['bin']=pd.qcut(result.divergence,10,labels=False)
b=result.groupby('bin').agg(kl=('divergence','median'),bayes=('bayes','mean'),classifier=('classifier','mean'),pairs=('model','size'))
assert (b.pairs==96).all() and (b.kl>0).all()
b.to_csv(HERE/'divergence_accuracy_bins.csv')
fig,ax=plt.subplots(figsize=(6.2,2.6),layout='constrained')
for name,label,color,marker in [('bayes','Bayes likelihood rule','#114570','o'),('classifier','Fitted classifier','#a04724','s')]:
    ax.plot(b.kl,b[name]*100,color=color,marker=marker,markersize=4,linewidth=1.4,label=label)
ax.set_xscale('log')
ax.set_ylim(45,103)
ax.axhline(50,lw=.7,ls=':',color='.5')
ax.set_xlabel('Median symmetrised document KL in bin (nats, log scale)')
ax.set_ylabel('Mean accuracy (%)')
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,fontsize=9,loc='lower right')
fig.savefig(M/'figures/full_document_divergence.pdf')
