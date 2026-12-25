"""The real-data models of Lai, Domke & Sheldon (NeurIPS 2024) written as
mixedjax formulas, each fitted with marginalize=True and marginalize=False.

    python examples/mixedjax_paper_models.py                # 8 small datasets
    python examples/mixedjax_paper_models.py eeg eth        # the large ones (slow)
    python examples/mixedjax_paper_models.py --chains 4 --warmup 1000 --samples 1000 dutch

Data: experiments/lmm/data/rdata/*.rda, from https://github.com/lll6924/hamiltonian_lme
(MIT). Priors are the paper's (see its npr/<name>.py scripts). The only
change of model is grouse: the paper's two group means m_brood, m_location
~ N(0, 1) appear only through their sum, written here as one intercept
~ N(0, sqrt 2); the posterior of every other parameter is unchanged.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import numpyro.distributions as dist

import mixedjax as mj

RDATA = Path(__file__).resolve().parents[1] / "experiments" / "lmm" / "data" / "rdata"


def read(name, key=None):
    import pyreadr
    return pyreadr.read_r(str(RDATA / f"{name}.rda"))[key or name]


HN = dist.HalfNormal


def cognitive_priors(alpha=(0, 10), beta=5, sigma=5, tau=5):
    return {"Intercept": dist.Normal(*alpha), "b": dist.Normal(0, beta),
            "sigma": HN(sigma), "sd": HN(tau), "cor": 1.0}


def models():
    """name -> (formula, data, family, priors, max_tree_depth)"""
    m = {}
    df = read("df_dillonE1")
    m["dillonE1"] = ("rt ~ int + (1 + int | subj) + (1 + int | item)", df, "lognormal",
                     cognitive_priors(), 10)
    for name in ("dutch", "english"):
        m[name] = ("NP1 ~ condition + (1 + condition | subject) + (1 + condition | item)",
                   read(f"df_{name}"), "gaussian", cognitive_priors(tau=1), 10)
    df = read("df_gg05_rc")
    df["c"] = np.where(df["condition"] == "objgap", 1.0, -1.0)
    m["gg05"] = ("RT ~ c + (1 + c | subj) + (1 + c | item) + (1 + c | experiment)", df,
                 "lognormal", cognitive_priors(), 10)
    df = read("df_gibsonwu")
    df["t"] = np.where(df["type"] == "subj-ext", 0.5, -0.5)
    m["mandarin"] = ("rt ~ t + (1 + t | subj) + (1 + t | item)", df, "lognormal",
                     cognitive_priors(), 10)
    df = read("df_gibsonwu2")
    df["t"] = np.where(df["condition"] == "subj-ext", 0.5, -0.5)
    m["mandarin2"] = ("rt ~ t + (1 + t | subj) + (1 + t | item)", df, "lognormal",
                      cognitive_priors(), 10)
    m["pupil"] = ("p_size ~ load + (1 + load | subj)", read("df_pupil_complete"), "gaussian",
                  cognitive_priors(alpha=(1000, 500), beta=100, sigma=1000, tau=1000), 10)
    df = read("grouseticks")
    df["year"] = df["YEAR"].astype(float)          # 95/96/97 as in the paper's code
    m["grouse"] = ("TICKS ~ year + cHEIGHT + (1 | BROOD) + (1 | LOCATION)", df, "gaussian",
                   {"Intercept": dist.Normal(0, np.sqrt(2)), "b": dist.Normal(0, 1),
                    "sd": dist.HalfCauchy(5), "sigma": dist.HalfCauchy(5)}, 10)
    m["eeg"] = ("n400 ~ cloze + (1 + cloze | subj) + (1 + cloze | item)",
                read("df_eeg_complete"), "gaussian",
                cognitive_priors(beta=10, sigma=50, tau=20), 10)
    df = read("InstEval")
    df["service"] = df["service"].astype(float)
    m["eth"] = ("y ~ service + (1 | s) + (1 | d) + (1 | dept)", df, "gaussian",
                {"Intercept": dist.Normal(0, 5), "b": dist.Normal(0, 1), "sigma": HN(1),
                 "sd": 1.0}, 12)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=["grouse", "dillonE1", "dutch", "english",
                                                  "gg05", "mandarin", "mandarin2", "pupil"])
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true", help="print each fit")
    a = ap.parse_args()
    specs = models()
    print(f"{'model':10s} {'marginalize':11s} {'N':>6s} {'D':>5s} {'warmup s':>8s} "
          f"{'sample s':>8s} {'steps':>6s} {'div':>5s} {'minESS':>7s} {'maxRhat':>7s} "
          f"{'ESS/s':>7s}")
    for name in a.names:
        formula, df, family, priors, depth = specs[name]
        for marg in (True, False):
            t0 = time.perf_counter()
            f = mj.fit(formula, df, family=family, priors=priors, marginalize=marg,
                       chains=a.chains, warmup=a.warmup, samples=a.samples, seed=a.seed,
                       max_tree_depth=depth)
            s = f.summary()
            D = sum(c.k * c.d for c in f.model.classes)
            print(f"{name:10s} {str(marg):11s} {len(f.model.y):6d} {D:5d} "
                  f"{f.timing['warmup']:8.1f} {f.timing['sample'] + f.timing['recover']:8.1f} "
                  f"{f.diagnostics['mean_tree_steps']:6.1f} {f.diagnostics['divergences']:5d} "
                  f"{s['ess'].min():7.0f} {s['rhat'].max():7.3f} {f.ess_per_second():7.1f}",
                  flush=True)
            if a.verbose:
                print(f, "\n")


if __name__ == "__main__":
    main()
