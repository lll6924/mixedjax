"""Aggregate run_lmm.py JSON results into markdown tables.

    python experiments/lmm/summarize.py [results_dir]

Per dataset and method: means over seeds of timings, steps per iteration,
divergences, min/median ESS of the global parameters theta, worst R-hat, and
min ESS per second of steady-state sampling (+ recovery for `marginal`).

Posterior agreement: for every global parameter, the largest
|mean_method - mean_marginal| / sd_marginal across parameters (seed-averaged
means). Values well below ~0.2 mean the samplers target the same posterior.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

METHODS = ["marginal", "noncentered", "centered"]


def load(d):
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        r = json.load(open(f))
        runs[(r["dataset"], r["method"])].append(r)
    return runs


def main(d):
    runs = load(d)
    order = ["grouse", "cognitive", "crossed3", "grouse_real", "dillonE1", "dutch", "english",
             "gg05", "mandarin", "mandarin2", "pupil", "eeg", "eth"]
    datasets = sorted({k[0] for k in runs}, key=lambda n: order.index(n) if n in order else 99)
    for ds in datasets:
        rs0 = next(runs[(ds, m)] for m in METHODS if (ds, m) in runs)[0]
        print(f"\n### {ds}  (N={rs0['N']}, random effects D={rs0['D']}, "
              f"{rs0['chains']} chains x {rs0['samples']} draws after {rs0['warmup']} warmup, "
              f"{len({r['seed'] for m in METHODS for r in runs.get((ds, m), [])})} seed(s))\n")
        print("| method | warmup s | compile s | sample s | recover s | steps/iter | divergences "
              "| θ min ESS | θ med ESS | max R̂ | u min ESS | θ min ESS/s | max posterior-mean gap |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        ref = runs.get((ds, "marginal"))
        ref_mean = ref_sd = None
        if ref:
            keys = ref[0]["posterior"].keys()
            ref_mean = {k: np.mean([r["posterior"][k][0] for r in ref]) for k in keys}
            ref_sd = {k: np.mean([r["posterior"][k][1] for r in ref]) for k in keys}
        for m in METHODS:
            rs = runs.get((ds, m))
            if not rs:
                continue
            f = lambda g: np.mean([g(r) for r in rs])
            gap = ""
            if ref_mean is not None:
                mean = {k: np.mean([r["posterior"][k][0] for r in rs]) for k in ref_mean}
                g, kmax = max((abs(mean[k] - ref_mean[k]) / ref_sd[k], k) for k in ref_mean)
                gap = f"{g:.2f} ({kmax})" if m != "marginal" else "—"
            print(f"| {m} | {f(lambda r: r['t_warmup']):.1f} | {f(lambda r: r['t_compile']):.1f} "
                  f"| {f(lambda r: r['t_sample']):.1f} | {f(lambda r: r['t_recover']):.1f} "
                  f"| {f(lambda r: r['mean_steps']):.1f} | {f(lambda r: r['divergences']):.0f} "
                  f"| {f(lambda r: r['theta']['min']):.0f} | {f(lambda r: r['theta']['median']):.0f} "
                  f"| {max(r['theta']['rhat_max'] for r in rs):.3f} | {f(lambda r: r['u']['min']):.0f} "
                  f"| {f(lambda r: r['theta_ess_per_s']['min']):.1f} | {gap} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results"))
