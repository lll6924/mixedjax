# mixedjax: brms-style mixed models in JAX, with one switch to marginalize

`mixedjax` (in `src/mixedjax`) fits Bayesian linear mixed-effects models
from lme4/brms formulas with NumPyro's NUTS. One argument, `marginalize`,
switches between two ways of running HMC:

- `marginalize=False` is the usual way, as in brms: HMC samples every
  varying effect (non-centered).
- `marginalize=True` integrates all varying effects out of the posterior
  analytically (Lai, Domke & Sheldon, NeurIPS 2024). HMC then runs only
  on the fixed effects, standard deviations, correlations and σ, and the
  varying effects are drawn exactly from p(r | θ, y) afterwards.

Both modes return the same parameters, under the same names, with the
same priors.

The paper can marginalize *all* classes only when every class shares one
scaled-identity covariance. Here any covariance works (a separate sd per
class, correlated intercepts and slopes) because the Woodbury matrix
F = Σ⁻¹ + BᵀB/σ² is factorized by the differentiable supernodal sparse
Cholesky in `src/sparse_cholesky`. Its sparsity pattern is analysed once,
and each log-density evaluation is a single numeric factorization.

```python
import mixedjax as mj

fit = mj.fit("rt ~ cond + (1 + cond | subj) + (1 + cond | item)", df,
             family="lognormal", marginalize=True,      # <- the switch
             chains=4, warmup=1000, samples=1000)
print(fit)                    # brms-like summary
fit.summary()                 # pandas: mean, sd, 2.5%, 97.5%, ess, rhat
fit.fixef(); fit.ranef("subj")
fit.draws["r_subj"]           # (chains, draws, levels, terms), exact draws
fit.timing, fit.diagnostics, fit.ess_per_second()
fit.predict(newdata, allow_new_levels=True)   # posterior predictive summary
fit.loo(); mj.loo_compare(fit, other_fit)     # PSIS-LOO model comparison
```

Example output on the real dillonE1 data, with 2 chains × 300 draws:

```
 Family: lognormal
Formula: rt ~ int + (1 + int | subj) + (1 + int | item)
   Data: 2855 observations
  Groups: subj (40 levels; Intercept, intlow), item (48 levels; Intercept, intlow)
  Draws: 2 chains x 300; marginalized: all [sparse Cholesky, D=176]
   Time: warmup 19.8s, sampling 4.5s, recovery 1.1s
  NUTS: 0 divergences, 8.0 leapfrog steps/draw

                              mean     sd   2.5%  97.5%      ess   rhat
b_Intercept                  6.489  0.046  6.397  6.578  599.342  1.003
b_intlow                     0.059  0.033 -0.000  0.122  753.852  0.998
sd_subj__Intercept           0.278  0.038  0.216  0.368  599.509  1.001
...
```

## What is supported

| | |
|---|---|
| **families** | `gaussian`, `lognormal` (Gaussian on log y; the log-likelihood includes the Jacobian) |
| **fixed effects** | `y ~ x + f + x:f + a*b`, `0 +` / `- 1`. Numeric columns enter as they are; string, categorical and boolean columns get treatment contrasts (reference = first level), named as in R (`fB`) |
| **varying effects** | `(1 + x \| g)` correlated, `(1 + x \|\| g)` uncorrelated, `(0 + x \| g)`, `(1 \| g1:g2)`, `(1 \| g1/g2)`, any number of crossed or nested factors |
| **marginalize** | `True` (all), `False` (none), or a list of classes, e.g. `["subj"]`; the paper's "marginalize one class" is `marginalize=["subj"]` |
| **solver** | `"auto"` (= sparse), `"sparse"`, `"dense"` (reference) |
| **missing data** | rows with NA in a used column are dropped (reported in the summary) |

### Parameter names (brms convention)

| name | meaning |
|---|---|
| `b_Intercept`, `b_<coef>` | population-level effects |
| `sd_<group>__<term>` | sd of a varying effect |
| `cor_<group>__<t1>__<t2>` | correlation between varying effects |
| `sigma` | residual sd |
| `r_<group>` | varying effects, `(levels, terms)` |

### Priors

Pass NumPyro distributions in a dict. For each parameter, the most
specific key wins:

| parameter | keys, most specific first |
|---|---|
| coefficient | `"b_<coef>"`, then `"Intercept"` (intercept only), then `"b"` |
| sd | `"sd_<group>__<term>"`, then `"sd_<group>"`, then `"sd"` |
| correlation | `"cor_<group>"`, then `"cor"` (an LKJ concentration, a float) |
| residual sd | `"sigma"` |

A plain number as an sd prior fixes that sd: `{"sd": 1.0}` gives
r ~ N(0, 1).

The defaults copy brms:
- Intercept ~ Student-t(3, median y, s)
- sd and σ ~ half-Student-t(3, 0, s), with s = max(2.5, mad y)
- LKJ(1) correlations
- flat priors on the other coefficients

One difference from brms: the intercept prior is placed on the intercept
of the *uncentred* design.

```python
import numpyro.distributions as dist
priors = {"Intercept": dist.Normal(0, 10), "b": dist.Normal(0, 5),
          "sigma": dist.HalfNormal(5), "sd": dist.HalfNormal(5), "cor": 1.0}
mj.fit(formula, df, family="lognormal", priors=priors, marginalize=False)
```

### Predictions

The methods follow brms. Each returns an array of shape `(draws, rows)`,
or a summary table:

| method | returns |
|---|---|
| `posterior_linpred` | η = Xb + Σ Z r |
| `posterior_epred` | E[y]: η for gaussian, exp(η + σ²/2) for lognormal |
| `posterior_predict` | draws of new observations |
| `fitted()` / `predict()` | `Estimate`, `Est.Error`, `Q2.5`, `Q97.5` per row, summarizing epred / predict |

They all take the same options:

| option | effect |
|---|---|
| `newdata` | a DataFrame, coded exactly as the training data. An unseen category in a fixed-effect column is an error. |
| `re_formula` | `None` includes all varying effects; `False` (or `"NA"`) gives population-level predictions; a list such as `["item"]` keeps only those classes |
| `allow_new_levels=True` | unseen group levels get effects drawn from N(0, Σ_g) under each posterior draw, like brms' `sample_new_levels="gaussian"`. Rows with the same new level share one draw. |
| `ndraws` | thins the draws |
| `seed` | random seed |

### Model comparison: PSIS-LOO

`fit.loo()` runs Pareto-smoothed importance-sampling leave-one-out
cross-validation. It follows Vehtari, Gelman & Gabry (2017) and the R
`loo` package:
- generalized-Pareto tail smoothing, with the Zhang–Stephens estimator
  and `loo`'s weakly informative prior on k
- tail length set from the relative efficiency r_eff of each
  observation's likelihood, computed across chains
- k-hat diagnostics, with threshold min(1 − 1/log₁₀ S, 0.7)

It reports `elpd_loo`, `p_loo` and `looic` with SEs, plus a pointwise
table. `mj.loo_compare(*fits, names=...)` ranks models by elpd, giving
paired differences and their SE.

The pointwise likelihood is conditional on the varying effects, as in
brms. With `marginalize=True` those effects are exact posterior draws,
so both modes estimate the same quantity. `fit.log_lik()` gives the
`(chains, draws, n)` matrix.

`fit.loo(kind="marginal")` instead uses p(yᵢ | y₋ᵢ, θ), with every
varying effect integrated out exactly. This is the LOO for
non-factorized multivariate normal models of Bürkner, Gabry & Vehtari
(2020, *Computational Statistics*; arXiv:1810.10559), applied to the
marginal Σ = σ²I + BΣ_vBᵀ of the mixed model, with Woodbury and F⁻¹ in
place of an N×N inverse:
- **Same estimand.** Each yᵢ is left out on its own and the rest of its
  group stays in, so the target p(yᵢ | y₋ᵢ) is the same as for the
  conditional kind.
- **Less to reweight.** PSIS only has to reweight θ, not θ and every
  group effect, so Pareto k comes out much smaller.
- **Works with either sampler.** It needs only the θ draws, so it works
  for fits made with either value of `marginalize`.
- **Size limit.** It forms a dense F⁻¹ for each draw, which caps D at
  3000.
- **Background.** On conditional vs marginal likelihoods for comparing
  latent-variable models, see Merkle, Furr & Rabe-Hesketh (2019,
  *Psychometrika*).

`mj.loo_compare(..., kind="marginal")` compares models on this kind.

On the paper's datasets, the marginal kind removed every Pareto k > 0.7
except one: grouse went from 25 to 0, gg05 from 2 to 0, and mandarin2
from 2 to 1. Against exact refit LOO, its pointwise errors on the hardest
observations were 2–3× smaller: 0.085 vs 0.255 on grouse, and 0.047 vs
0.104 on gg05. See [experiments/lmm](experiments/lmm/README.md).

Real dillonE1, 4 chains × 500 draws (about 20 s per fit; LOO takes 2.5 s
for all three models):

```
            elpd_diff  se_diff  elpd_loo  se_elpd_loo  p_loo    looic
maximal           0.0      0.0  -21098.0         49.5  100.2  42196.0
intercepts       -5.6      4.1  -21103.6         49.5   73.8  42207.2
subj only       -53.2     10.3  -21151.1         49.4   39.6  42302.3
```

All Pareto k < 0.7. The models are, in order:
- maximal: `(1 + int | subj) + (1 + int | item)`
- intercepts: `(1 | subj) + (1 | item)`
- subj only: `(1 | subj)`

### Lower-level access

`mj.MixedModel(formula, data, family, priors, marginalize)` exposes the
following:
- `.model`: a NumPyro model with no arguments, usable with any NumPyro
  inference.
- `.recover(key, sample)`: exact draws of the marginalized effects.
- `.set_marginalize(...)`: changes the switch without rebuilding the model.
- `.fit(...)`: runs NUTS. It accepts `chains`, `warmup`, `samples`,
  `seed`, `target_accept`, `max_tree_depth`, `chain_method`,
  `progress_bar`, and any other NUTS keyword.

Importing `mixedjax` turns on JAX float64. The marginal likelihood
subtracts two large quadratic forms, and float32 is not precise enough
for that once N reaches the thousands.

## Tests

`tests/test_mixedjax.py` has 25 tests:
- formula parsing and design coding
- the marginal model's log density against dense O(N³) Gaussian algebra,
  for each formula form, both solvers, subset marginalization, lognormal
  and fixed sd
- sparse and dense gradients against each other
- recovered effects against the exact conditional mean and covariance
- an end-to-end fit, checking that marginalized and vanilla posteriors agree
- PSIS-LOO against the exact LOO predictive of a conjugate normal model
  (including an outlier), and k-hat against known Pareto tails
- predictions: in-sample and `newdata` against hand computation,
  `re_formula`, new levels (shared draws, population sd), unseen
  categories, lognormal `epred`, predictive variance, interval coverage
- `log_lik` against scipy, LOO agreement between samplers, `loo_compare`
- marginal-LOO log densities against dense Gaussian conditioning, and
  agreement of marginal and conditional elpd with smaller Pareto k

```bash
.venv/bin/python -m pytest tests/test_mixedjax.py -q
```

## The paper's models as formulas

[`examples/mixedjax_paper_models.py`](examples/mixedjax_paper_models.py)
writes all ten real-data models of the paper as formulas with the
paper's priors, and fits each one with `marginalize=True` and with
`marginalize=False`:

```bash
.venv/bin/python examples/mixedjax_paper_models.py            # 8 small datasets
```

```bash
.venv/bin/python examples/mixedjax_paper_models.py eeg eth    # large, slow
```

Output with the defaults (2 chains × 500 draws after 500 warmup, seed 0,
Apple M5 CPU):

| model | marginalize | warmup s | sample s | steps/draw | divergences | min ESS | max R̂ | ESS/s |
|---|---|---|---|---|---|---|---|---|
| grouse | **True** | 6.1 | 2.3 | 11.8 | 0 | 318 | 1.017 | **138** |
| | False | 3.2 | 1.8 | 89.2 | 34 | 8 | 1.112 | 4.7 |
| dillonE1 | **True** | 17.6 | 6.2 | 10.0 | 0 | 306 | 1.005 | **50** |
| | False | 6.5 | 2.5 | 30.9 | 0 | 109 | 1.007 | 43 |
| dutch | **True** | 7.6 | 2.9 | 7.6 | 0 | 859 | 1.000 | **298** |
| | False | 2.5 | 1.2 | 15.0 | 0 | 278 | 1.011 | 231 |
| english | True | 10.6 | 4.4 | 8.8 | 0 | 660 | 1.000 | 151 |
| | **False** | 2.8 | 1.5 | 22.8 | 0 | 240 | 1.010 | **160** |
| gg05 | **True** | 17.0 | 6.8 | 16.0 | 40 | 364 | 1.007 | **54** |
| | False | 15.4 | 21.2 | 958 | 107 | 49 | 1.047 | 2.3 |
| mandarin | **True** | 7.3 | 3.8 | 10.2 | 0 | 780 | 1.000 | **208** |
| | False | 3.3 | 1.4 | 15.7 | 0 | 232 | 1.008 | 165 |
| mandarin2 | True | 6.5 | 4.1 | 12.0 | 0 | 481 | 1.002 | 119 |
| | **False** | 2.3 | 1.6 | 29.4 | 0 | 279 | 1.025 | **179** |
| pupil | **True** | 4.9 | 1.6 | 7.3 | 0 | 286 | 1.002 | **174** |
| | False | 8.9 | 6.4 | 296 | 0 | 138 | 1.013 | 22 |

- **ESS/s** is the minimum ESS over the global parameters, per second of
  sampling plus recovery.
- **Sample s** here includes compiling the sampling loop, which takes a
  few seconds and penalizes both modes. The careful timing protocol,
  with 3 seeds × 4 chains × 1000 draws, is in
  [experiments/lmm](experiments/lmm/README.md).
- **Overall pattern.** With `marginalize=True`, every model mixes better
  per draw, with 1.5–60× fewer leapfrog steps. It wins clearly where
  vanilla HMC struggles: grouse (funnel), gg05 (depth limit) and pupil.
  It roughly ties on the well-behaved cognitive models.

## Limitations

- Only Gaussian and lognormal likelihoods can be marginalized; the
  trick needs a Gaussian likelihood with Σ_y = σ²I. Other families
  (binomial, Poisson) would need a sampled-only path or a Laplace
  approximation, and neither is implemented.
- Residual-scale submodels (brms `sigma ~ ...`) and distributional
  parameters are not supported. Neither are splines, `gr(..., by=)`, or
  autocorrelation structures.
- Fixed effects are always sampled. They could be marginalized too
  under Gaussian priors.
- Leave-one-group-out is not implemented. Neither is moment matching or
  reloo for observations with high k.
- Marginalization makes each gradient more expensive, because it
  factorizes F. When F's Cholesky factor fills in heavily it is slow.
  ETH (3 crossed classes, D=4114) has about 2.2M nonzeros in L and costs
  about 0.23 s per gradient on CPU. There, the paper's eigendecomposition
  trick for a shared scaled-identity covariance is the cheaper route, and
  it is not implemented here.
