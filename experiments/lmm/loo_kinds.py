"""Does marginalization help LOO? Conditional vs marginal PSIS-LOO on the
paper's real datasets, with exact refit-based LOO for the hardest points.

    python experiments/lmm/loo_kinds.py [--refit grouse gg05] [--n-refit 5]

For each dataset: one marginalized fit (4 chains x 1000 draws), then PSIS-LOO
with the conditional likelihood p(y_i | theta, r) and with the marginal
likelihood p(y_i | y_{-i}, theta). For the --refit datasets, the n
observations with the largest conditional Pareto k are left out one at a
time and the model refitted, giving the exact elpd_i = log p(y_i | y_{-i})
(plain Monte Carlo over the refit's draws, no importance sampling).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import mixedjax as mj  # noqa: E402
from mixedjax_paper_models import models  # noqa: E402

KW = dict(chains=4, warmup=1000, samples=1000, seed=0)


def exact_elpd_i(spec, i, depth):
    formula, df, family, priors, _ = spec
    train = df.drop(index=df.index[i])
    f = mj.fit(formula, train, family=family, priors=priors, max_tree_depth=depth, **KW)
    row = df.iloc[[i]]
    eta = f.posterior_linpred(newdata=row, allow_new_levels=True, seed=i)[:, 0]
    sig = f.draws["sigma"].reshape(-1)
    y = float(row[formula.split("~")[0].strip()].iloc[0])
    if family == "lognormal":
        ll = norm.logpdf(np.log(y), eta, sig) - np.log(y)
    else:
        ll = norm.logpdf(y, eta, sig)
    return float(logsumexp(ll) - np.log(ll.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["grouse", "dillonE1", "dutch", "english",
                                                  "gg05", "mandarin", "mandarin2", "pupil"])
    ap.add_argument("--refit", nargs="*", default=["grouse", "gg05"])
    ap.add_argument("--n-refit", type=int, default=5)
    a = ap.parse_args()
    specs = models()
    print(f"{'model':10s} {'kind':12s} {'elpd_loo':>10s} {'se':>6s} {'p_loo':>7s} "
          f"{'k>0.7':>6s} {'k>0.5':>6s} {'max k':>6s} {'time s':>7s}", flush=True)
    for name in a.names:
        formula, df, family, priors, depth = specs[name]
        f = mj.fit(formula, df, family=family, priors=priors, max_tree_depth=depth, **KW)
        res = {}
        for kind in ("conditional", "marginal"):
            t0 = time.perf_counter()
            l = f.loo(kind)
            dt = time.perf_counter() - t0
            k = l.pointwise["pareto_k"].values
            res[kind] = l
            print(f"{name:10s} {kind:12s} {l.elpd_loo:10.1f} {l.se_elpd_loo:6.1f} "
                  f"{l.p_loo:7.1f} {np.sum(k > 0.7):6d} {np.sum(k > 0.5):6d} "
                  f"{k.max():6.2f} {dt:7.1f}", flush=True)
        if name in a.refit:
            kc = res["conditional"].pointwise["pareto_k"].values
            for i in np.argsort(-kc)[:a.n_refit]:
                ex = exact_elpd_i(specs[name], int(i), depth)
                c = res["conditional"].pointwise.iloc[i]
                g = res["marginal"].pointwise.iloc[i]
                print(f"  {name} obs {i:4d}: exact {ex:9.3f} | conditional {c.elpd_loo:9.3f} "
                      f"(k {c.pareto_k:.2f}, err {c.elpd_loo - ex:+.3f}) | marginal "
                      f"{g.elpd_loo:9.3f} (k {g.pareto_k:.2f}, err {g.elpd_loo - ex:+.3f})",
                      flush=True)


if __name__ == "__main__":
    main()
