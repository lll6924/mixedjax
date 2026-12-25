"""Run NUTS on an LMM with three strategies and record efficiency metrics.

  marginal     sample Theta only; all random effects integrated out with the
               sparse-Cholesky marginal likelihood, then recovered exactly
  centered     vanilla: sample Theta and every random effect u
  noncentered  vanilla with the non-centered parameterization u = mu + S z

NUTS settings follow the paper (NumPyro defaults): dual-averaging step size,
adaptive diagonal mass matrix, target accept 0.8, max tree depth 10
(12 for ETH, as in the paper).

Usage:
  python experiments/lmm/run_lmm.py --dataset grouse --seeds 0 1 2 \
      --warmup 1000 --samples 1000 --chains 4 --out experiments/lmm/results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import MCMC, NUTS

sys.path.insert(0, str(Path(__file__).parent))
import lmm  # noqa: E402

jax.config.update("jax_enable_x64", True)


def theta_components(data, s):
    """Scalar global parameters as {name: (chains, samples)} arrays."""
    out = {}
    for i in range(s["beta"].shape[-1]):
        out[f"beta[{i}]"] = s["beta"][..., i]
    out["sigma"] = s["sigma"]
    for c in data.classes:
        if c.fixed_tau is None:
            tau = s[f"tau_{c.name}"]
            for j in range(c.d):
                out[f"tau_{c.name}[{j}]"] = tau[..., j]
        if c.d > 1:
            L = s[f"Lcorr_{c.name}"]
            for i in range(1, c.d):
                for j in range(i):
                    # correlation Omega[i, j] = sum_k L[i, k] L[j, k]
                    out[f"rho_{c.name}[{i},{j}]"] = jnp.sum(L[..., i, :] * L[..., j, :], -1)
        if c.has_mean:
            out[f"mu_{c.name}"] = s[f"mu_{c.name}"]
    return out


def recover_all(m: lmm.Marginalizer, s, key):
    """Exact draws of all random effects, one per posterior sample."""
    C, S = s["sigma"].shape
    flat = jax.tree_util.tree_map(lambda x: x.reshape((C * S,) + x.shape[2:]), s)

    @jax.jit
    def one(i, k):
        return m.recover(k, *lmm.globals_from_samples(m.data, flat, i))

    keys = jax.random.split(key, C * S)
    draws = jax.lax.map(lambda a: one(*a), (jnp.arange(C * S), keys), batch_size=256)
    return jax.tree_util.tree_map(lambda x: x.reshape((C, S) + x.shape[1:]), draws)


def ess_stats(arrs):
    """min / median ESS and max R-hat over a dict of (chains, samples, ...)."""
    ess, rhat = [], []
    for x in arrs.values():
        x = np.asarray(x).reshape(x.shape[0], x.shape[1], -1)
        ess.append(effective_sample_size(x))
        rhat.append(split_gelman_rubin(x))
    ess, rhat = np.concatenate(ess), np.concatenate(rhat)
    return dict(min=float(np.min(ess)), median=float(np.median(ess)),
                rhat_max=float(np.max(rhat)), n=int(ess.size))


def run(data, method, seed, warmup, samples, chains):
    if method == "marginal":
        m = lmm.Marginalizer(data)
        model = m.model
        args = ()
    else:
        m = None
        model = lmm.vanilla_centered if method == "centered" else lmm.vanilla_noncentered
        args = (data,)
    mcmc = MCMC(NUTS(model, target_accept_prob=0.8, max_tree_depth=data.max_tree_depth),
                num_warmup=warmup, num_samples=samples, num_chains=chains,
                chain_method="sequential", progress_bar=False)
    key = jax.random.PRNGKey(seed)
    k_warm, k_run, k_rec = jax.random.split(key, 3)

    t0 = time.perf_counter()
    mcmc.warmup(k_warm, *args, extra_fields=("num_steps", "diverging"), collect_warmup=False)
    jax.block_until_ready(mcmc.post_warmup_state)   # dispatch is async
    t_warm = time.perf_counter() - t0
    # Compile the sampling loop with a 5-sample probe (changing num_samples
    # does not trigger recompilation), then time the real run from the same
    # post-warmup state: t_sample is steady-state sampling time.
    state = mcmc.post_warmup_state
    mcmc.num_samples = 5
    t0 = time.perf_counter()
    mcmc.run(k_run, *args, extra_fields=("num_steps", "diverging"))
    jax.block_until_ready(mcmc.get_samples())
    t_compile = time.perf_counter() - t0
    mcmc.num_samples = samples
    mcmc.post_warmup_state = state
    t0 = time.perf_counter()
    mcmc.run(k_run, *args, extra_fields=("num_steps", "diverging"))
    jax.block_until_ready(mcmc.get_samples())
    t_run = time.perf_counter() - t0

    s = mcmc.get_samples(group_by_chain=True)
    extra = mcmc.get_extra_fields(group_by_chain=True)
    t_rec = 0.0
    if method == "marginal":
        t0 = time.perf_counter()
        us = recover_all(m, s, k_rec)
        jax.block_until_ready(us)
        t_rec = time.perf_counter() - t0
    else:
        us = {f"u_{c.name}": s[f"u_{c.name}"] for c in data.classes}

    theta = theta_components(data, s)
    th, uu = ess_stats(theta), ess_stats(us)
    # ESS/s uses steady-state sampling time (+ recovery for marginal, which
    # is part of producing the random-effect draws).
    t_eff = t_run + t_rec
    res = dict(
        dataset=data.name, method=method, seed=seed, chains=chains, warmup=warmup,
        samples=samples, N=data.N, D=data.D,
        t_warmup=t_warm, t_compile=t_compile, t_sample=t_run, t_recover=t_rec,
        t_total=t_warm + t_compile + t_run + t_rec,
        divergences=int(np.sum(extra["diverging"])),
        mean_steps=float(np.mean(extra["num_steps"])),
        theta=th, u=uu,
        theta_ess_per_s=dict(min=th["min"] / t_eff, median=th["median"] / t_eff),
        u_ess_per_s=dict(min=uu["min"] / t_eff, median=uu["median"] / t_eff),
        posterior={k: [float(np.mean(v)), float(np.std(v))] for k, v in theta.items()},
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    help="synthetic: " + ", ".join(lmm.DATASETS) + "; real: see real_data.py")
    ap.add_argument("--methods", nargs="*", default=["marginal", "centered", "noncentered"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = lmm.get_dataset(args.dataset)
    for seed in args.seeds:
        for method in args.methods:
            r = run(data, method, seed, args.warmup, args.samples, args.chains)
            fn = out / f"{args.dataset}_{method}_seed{seed}.json"
            fn.write_text(json.dumps(r, indent=1))
            print(f"{args.dataset:10s} {method:12s} seed={seed} total={r['t_total']:8.1f}s "
                  f"(warm {r['t_warmup']:.1f} compile {r['t_compile']:.1f} "
                  f"run {r['t_sample']:.1f} rec {r['t_recover']:.1f}) "
                  f"steps/iter={r['mean_steps']:6.1f} div={r['divergences']:4d} | "
                  f"theta ESS min/med {r['theta']['min']:7.0f}/{r['theta']['median']:7.0f} "
                  f"rhat {r['theta']['rhat_max']:.3f} | u ESS min/med "
                  f"{r['u']['min']:7.0f}/{r['u']['median']:7.0f} | "
                  f"theta minESS/s {r['theta_ess_per_s']['min']:8.2f}", flush=True)


if __name__ == "__main__":
    main()
