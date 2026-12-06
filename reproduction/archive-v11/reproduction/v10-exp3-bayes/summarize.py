"""Aggregate each tree first and bootstrap matched tree-seed blocks."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.special import expit

from sweep import BASE_SEED, CONFIGS, DRAWS, HERE, SEEDS

def summarize(input_dir,output_dir,protocol):
    rng=np.random.default_rng(38011)
    bootstrap=rng.integers(0,len(SEEDS),size=(20000,len(SEEDS)))
    settings=json.loads(protocol.read_text())["settings"]
    ids=np.arange(16)
    levels=np.array([[(int(i)^int(j)).bit_length() for j in ids] for i in ids])
    by_tree = []
    by_pair = []
    checks = []
    for config in CONFIGS:
        d0,alpha=settings[str(config)]
        for seed in SEEDS:
            with np.load(input_dir/f"s{seed}_c{config}.npz", allow_pickle=False) as raw:
                assert int(raw["seed"])==seed and int(raw["config"])==config
                checks.append(dict(config=config, seed=seed, sha256=str(raw["hash"]),root_sha256=str(raw["root_hash"]),
                                   updates=int(raw["updates"]),fallbacks=int(raw["fallbacks"]), **json.loads(str(raw["validation"]))))
                scores = raw["scores"]
            assert scores.shape==(16,DRAWS,16) and np.isfinite(scores).all()
            own = np.stack([scores[i,:,i] for i in ids])
            delta = own[:,:,None] - scores
            posterior = expit(abs(delta))
            decisions = (delta>0).astype(float) + .5*(delta==0)
            for i in ids:
                for j in ids[i+1:]:
                    confidence = (posterior[i,:,j].mean()+posterior[j,:,i].mean())/2
                    hard = (decisions[i,:,j].mean()+decisions[j,:,i].mean())/2
                    by_pair.append(dict(config=config,seed=seed,level=levels[i,j],leaf_i=i,leaf_j=j,
                                        bayes=confidence,likelihood_rule_accuracy=hard))
            for h in range(5):
                # Average rival scores on each source doc before estimating MC errors.
                averaged = np.array([posterior[i][:,levels[i]==h].mean(1) for i in ids])
                hard = np.mean([decisions[i][:,levels[i]==h].mean() for i in ids])
                mc_se = np.sqrt(averaged.var(1,ddof=1).sum()/DRAWS)/len(ids)
                by_tree.append(dict(config=config,alpha=alpha,d0=d0,seed=seed,level=h,
                                    bayes=averaged.mean(),conditional_mc_se=mc_se,likelihood_rule_accuracy=hard))
    checks=pd.DataFrame(checks)
    assert checks.groupby("seed").root_sha256.nunique().eq(1).all()
    trees=pd.DataFrame(by_tree)
    summaries = []
    contrasts = []
    for config in CONFIGS:
        for h in range(5):
            cell=trees[(trees.config==config)&(trees.level==h)].sort_values("seed")
            assert list(cell.seed)==list(SEEDS)
            est=cell.bayes.to_numpy()
            low,high=np.quantile(est[bootstrap].mean(1),[.025,.975])
            d0,alpha=settings[str(config)]
            summaries.append(dict(config=config,d0=d0,alpha=alpha,level=h,mean=est.mean(),low=low,high=high,
                                  seed_sd=est.std(ddof=1),min=est.min(),max=est.max(),mc_se=np.linalg.norm(cell.conditional_mc_se)/len(cell),
                                  likelihood_rule_accuracy=cell.likelihood_rule_accuracy.mean()))
    for left,right in [(106,65),(106,10),(10,65),(106,9031),(106,9032),(9032,9031)]:
        for h in range(1,5):
            sub=trees[trees.level==h].pivot(index="seed",columns="config", values="bayes").sort_index()
            diff=(sub[left]-sub[right]).to_numpy()
            low,high=np.quantile(diff[bootstrap].mean(1),[.025,.975])
            contrasts.append(dict(left=left,right=right,level=h,mean_difference=diff.mean(),
                                  low=low,high=high,positive_seeds=(diff>0).sum(),negative_seeds=(diff<0).sum()))
    summary=pd.DataFrame(summaries)
    assert np.all((summary["mean"]>=.5)&(summary["mean"]<=1))
    assert np.all(summary.loc[summary.level==0,"mean"]==.5)
    output_dir.mkdir(parents=True,exist_ok=True)
    trees.to_csv(output_dir/"trees.csv",index=False)
    pd.DataFrame(by_pair).to_csv(output_dir/"pairs.csv.gz",index=False)
    pd.DataFrame(checks).to_csv(output_dir/"validation.csv",index=False)
    summary.to_csv(output_dir/"summary.csv",index=False)
    pd.DataFrame(contrasts).to_csv(output_dir/"paired_contrasts.csv",index=False)
    return summary

def plot(summary,output_dir):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.size":8, "font.family":"DejaVu Sans", "pdf.fonttype":42, "ps.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.78),sharey=True)
    for panel,(ids,param,fixed) in enumerate([((106,10,65),"α","(a)  Fixed initial scale 2"),
                                              ((9031,9032,106),"d₀","(b)  Fixed decay 3")]):
        ax=axes[panel]
        for idx,(key,color,marker) in enumerate(zip(ids,("#186B85","#A94E10","#5F4B8B"),("o","s","^"))):
            d=summary[summary.config==key].sort_values("level")
            value=d.alpha.iloc[0] if panel==0 else d.d0.iloc[0]
            x=d.level.to_numpy(dtype=float) + (idx-1)*.052
            ax.errorbar(x,d["mean"],yerr=np.maximum(0,np.array([d["mean"]-d.low,d.high-d["mean"]])),
                        label=f"{param} = {value:g}",color=color,marker=marker,ms=3.9,
                        capsize=2.4,linewidth=1.25,elinewidth=.9,markeredgewidth=.85)
        ax.set(title=fixed, xlabel="LCA level", xlim=(-.14,4.17),xticks=range(5),ylim=(.469,1.027),yticks=np.arange(.5,1.01,.1))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#d7d9d9",lw=.55)
        ax.legend(loc="lower right",frameon=False,fontsize=7.1)
        ax.tick_params(length=3)
    axes[0].set_ylabel("Bayes accuracy")
    fig.subplots_adjust(left=.087,right=.989,bottom=.18,top=.89,wspace=.13)
    fig.savefig(output_dir/"exp3_bayes.pdf")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reproduction",type=Path,default=HERE.parent)
    p.add_argument("--scores",type=Path,default=HERE/"scores")
    p.add_argument("--out",type=Path,default=HERE)
    args=p.parse_args()
    protocol=args.reproduction/"outputs/r16_exp3/rerun/protocol.json"
    plot(summarize(args.scores,args.out,protocol),args.out)
