"""KL of the observable composition counts from every pair of archived symbolic leaf rates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import kl_div
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'outputs/rev14_exp2'


def count_kl(ap, bp, aq, bq):
    return kl_div(ap,aq) + (1+ap)*kl_div(bp,bq)


def numerical_check(ap,bp,aq,bq):
    total = 0.
    # N-1 ~ Pois(ap); T | N=n ~ Pois(n*bp) for T, total surplus sentences.
    for n0 in range(int(poisson.ppf(1-1e-14,ap))+1):
        n = n0+1
        t = np.arange(int(poisson.ppf(1-1e-14,n*bp))+1)
        logp = poisson.logpmf(n0,ap)+poisson.logpmf(t,n*bp)
        logq = poisson.logpmf(n0,aq)+poisson.logpmf(t,n*bq)
        total += np.sum(np.exp(logp)*(logp-logq))
    assert np.isclose(total,count_kl(ap,bp,aq,bq),rtol=1e-9,atol=1e-10)


def measure(rates_path):
    corpus, seed = rates_path.stem.split('_')[1:]
    frame = pd.read_csv(rates_path).set_index('class_id')
    p = pd.read_csv(DATA/f'pairs_{corpus}_{seed}.csv.gz')
    a,b = frame.loc[p.class_i,['paragraph_rate','sentence_rate']].to_numpy().T
    c,d = frame.loc[p.class_j,['paragraph_rate','sentence_rate']].to_numpy().T
    # The two directed document bounds are averaged only for the unordered-pair summary.
    p['mean_directed_count_kl'] = (count_kl(a,b,c,d)+count_kl(c,d,a,b))/2
    assert np.all(p.mean_directed_count_kl >= 0)
    for ix in [0,len(p)//2,len(p)-1]:
        numerical_check(a[ix],b[ix],c[ix],d[ix])
    return p.groupby(['corpus','seed','lca_level']).mean_directed_count_kl.agg(['size','mean']).reset_index()


if __name__ == '__main__':
    table = pd.concat([measure(f) for f in sorted(DATA.glob('rates_*.csv'))],ignore_index=True)
    assert len(table[['corpus','seed']].drop_duplicates())==12
    table.to_csv(HERE/'symbolic_count_bounds.csv', index=False)
    print(table.groupby(['corpus','lca_level'])['mean'].mean().to_string())
