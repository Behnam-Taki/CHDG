"""Post hoc re-estimate of the family KL multipliers (kappa) from the root priors of the symbolic generator.

Rule stated in the manuscript: kappa_f is based on the mean pairwise KL divergence between distributions drawn
independently from family f's root prior. Priors (Section 3.2.3):
  Poisson rate        lambda ~ Gamma(shape 10, scale 0.5)
  Gaussian component  mean ~ N(3 * 2.5**(k-1), 1), variance ~ N(2, 1) conditioned on > 0, k = 1, 2, 3
  Categorical         p ~ Dirichlet(1, ..., 1) for n = 2..6 states (POS rows, bank weights), and Dirichlet(30, 60, 10)
Reports mean, median and a bootstrap 95% interval of the mean (pairs are independent draws).
"""
import json
import numpy as np

rng = np.random.default_rng(20261205)
N = 200_000


def boot_ci(x, B=2000):
    idx = rng.integers(0, len(x), (B, len(x) // 20))   # subsampled bootstrap for speed; scaled below
    means = x[idx].mean(axis=1)
    se = means.std() / np.sqrt(20)
    return float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)


def summarise(name, kl):
    kl = np.asarray(kl, float)
    lo, hi = boot_ci(kl)
    return dict(family=name, pairs=len(kl), mean=float(kl.mean()), median=float(np.median(kl)),
                ci95_mean=[lo, hi], p90=float(np.quantile(kl, 0.9)))


rows = []
# Poisson
a, b = rng.gamma(10, 0.5, N), rng.gamma(10, 0.5, N)
rows.append(summarise("Poisson", b - a + a * np.log(a / b)))

# Gaussian, per component and pooled
def pos_normal(mu, sd, n):
    out = rng.normal(mu, sd, n)
    bad = out <= 0
    while bad.any():
        out[bad] = rng.normal(mu, sd, bad.sum()); bad = out <= 0
    return out

pooled = []
for k in (1, 2, 3):
    m = 3 * 2.5 ** (k - 1)
    mp, mq = rng.normal(m, 1, N), rng.normal(m, 1, N)
    vp, vq = pos_normal(2, 1, N), pos_normal(2, 1, N)
    kl = 0.5 * (np.log(vq / vp) + (vp + (mp - mq) ** 2) / vq - 1)
    rows.append(summarise(f"Gaussian component {k}", kl)); pooled.append(kl)
rows.append(summarise("Gaussian (pooled)", np.concatenate(pooled)))

# Categorical
for n in (2, 3, 4, 5, 6):
    p, q = rng.dirichlet(np.ones(n), N), rng.dirichlet(np.ones(n), N)
    rows.append(summarise(f"Categorical Dir(1) n={n}", (p * np.log(p / q)).sum(1)))
p, q = rng.dirichlet([30, 60, 10], N), rng.dirichlet([30, 60, 10], N)
rows.append(summarise("Categorical Dir(30,60,10)", (p * np.log(p / q)).sum(1)))

print(f"{'family':32s} {'mean':>8s} {'median':>8s} {'95% CI of mean':>22s}")
for r in rows:
    print(f"{r['family']:32s} {r['mean']:8.3f} {r['median']:8.3f}   [{r['ci95_mean'][0]:.3f}, {r['ci95_mean'][1]:.3f}]")
ref = {r['family']: r for r in rows}
print("\nRatios of medians to Poisson (paper uses kappa_G/kappa_P = 0.5, kappa_C/kappa_P = 0.3):")
for f in ("Gaussian (pooled)", "Categorical Dir(1) n=4", "Categorical Dir(1) n=2", "Categorical Dir(30,60,10)"):
    print(f"  {f:30s} median ratio {ref[f]['median']/ref['Poisson']['median']:.2f}   mean ratio {ref[f]['mean']/ref['Poisson']['mean']:.2f}")
json.dump(rows, open("kappa_recalibration.json", "w"), indent=2)
