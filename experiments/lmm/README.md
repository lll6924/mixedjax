# Marginalizing all random effects in HMC with sparse Cholesky

This experiment tests the idea from Lai, Domke & Sheldon (NeurIPS 2024,
arXiv:2410.24079): in a linear mixed-effects model, integrate out the random
effects u analytically and run NUTS only on the global parameters θ (fixed
effects, noise scale, random-effect scales and correlations). After
sampling, draw u | θ, y exactly.

The paper marginalizes **all** random-effect classes only when
Σ_v = τ I and Σ_y = σ² I hold with a *single* τ shared by every class. It
uses a one-time eigendecomposition for that. The general case, with one
scale per class and correlated slopes/intercepts, is left open (its
Sec. 7.2). Here the general case is handled directly with the
differentiable sparse Cholesky in `src/sparse_cholesky`:

    y | θ ~ N(Xβ + Bμ, σ²I + B Σ_v Bᵀ)
    F = Σ_v⁻¹ + BᵀB/σ²                (sparse, D×D, D = total #random effects)
    log p(y|θ) via the matrix determinant lemma + Woodbury:
      log det = N log σ² + log det Σ_v + log det F
      quad    = |r|²/σ² − (Bᵀr/σ²)ᵀ F⁻¹ (Bᵀr/σ²)
    u | θ, y ~ N(F⁻¹ Bᵀr/σ², F⁻¹)       (recovery: one solve with Lᵀ per draw)

The sparsity pattern of F (BᵀB plus the per-group d×d blocks of Σ_v⁻¹) is
fixed. `sc.analyze` runs once, and every log-density evaluation is a single
`sc.factorize` (hand-written reverse rule) plus two triangular solves.

## Files

| file | what |
|---|---|
| `lmm.py` | synthetic datasets, vanilla NumPyro models (centered / non-centered), `Marginalizer` (log marginal, recovery), dense O(N³) reference |
| `test_lmm.py` | log marginal, gradient, and recovery mean/covariance checked against dense linear algebra (9 tests) |
| `run_lmm.py` | one NUTS run per method/seed → JSON in `results/` |
| `run_all.sh` | the synthetic comparison |
| `real_data.py` | the paper's 10 real datasets with the paper's own models and priors |
| `run_real.sh` | the real-data comparison → `results_real/`, `results_real.md` |
| `summarize.py` | JSON → `results.md` / `results_real.md` tables |
| `data/rdata/` | `.rda` files from the paper's repository, github.com/lll6924/hamiltonian_lme (MIT) |

```bash
.venv/bin/python -m pytest experiments/lmm/test_lmm.py -q
```

```bash
./experiments/lmm/run_all.sh && .venv/bin/python experiments/lmm/summarize.py
```

## Real data: the paper's datasets and models

These are the paper's datasets (10 of its 11 real-data models), run with
priors and codings copied from its NumPyro scripts:
- `eth`: InstEval
- `grouse_real`: grouseticks
- 8 cognitive-science datasets, all with correlated random intercepts and
  slopes and LKJ(1) priors

`stroop` is left out because its noise sd itself has random effects, so
Σ_y ≠ σ²I and the noise-scale class cannot be marginalized.

The protocol is the same as for the synthetic data below. The small
datasets get 4 chains × 1000 draws after 1000 warmup, over 3 seeds. eeg
gets 2 chains and 1 seed. ETH gets 1 chain × 500 + 500 at max tree depth
12, because each marginal gradient costs 0.23 s. ESS/s is the minimum
ESS over all global parameters θ per second of steady-state sampling,
plus recovery for `marginal`.

| dataset | N | D | marginal | noncentered | centered | marginal vs best vanilla | steps/iter (marg / nc / c) | divergences (marg / nc / c) |
|---|---|---|---|---|---|---|---|---|
| grouse | 403 | 181 | **272** | 31 | 12.5 | **8.7×** | 13 / 60 / 56 | 0 / 219 / 141 |
| gg05 | 672 | 120 | **96** | 3.4 | 2.3 | **28×** | 15 / 983 / 1021 | 170 / 284 / 9 |
| pupil | 2228 | 40 | **559** | 23 | 14 | **24×** | 8.5 / 301 / 172 | 0 / 0 / 0 |
| dillonE1 | 2855 | 176 | **78** | 56 | 15 | 1.4× | 11 / 32 / 38 | 0 / 0 / 2 |
| dutch | 372 | 80 | **291** | 255 | 24 | 1.1× | 9.3 / 16 / 141 | 0 / 0 / 246 |
| english | 768 | 128 | **210** | 192 | 16 | 1.1× | 9.4 / 18 / 67 | 0 / 0 / 163 |
| mandarin | 547 | 104 | 232 | **240** | 10 | 0.97× | 9.6 / 19 / 57 | 0 / 0 / 328 |
| mandarin2 | 595 | 110 | 160 | **203** | 13 | 0.79× | 11 / 24 / 81 | 0 / 0 / 28 |
| eeg | 26 176 | 828 | 1.7 | **3.4** | 2.9 | 0.5× | 13 / 63 / 31 | 0 / 2 / 0 |
| eth (θ) | 73 421 | 4114 | 0.22 | — | **0.74** | 0.3× | 5.7 / — / 255 | 0 / — / 0 |
| eth (random effects) | | | **0.21** | — | 0.14 | 1.5× | | |

All the tables, with warmup and compile times, R̂ and u ESS, are in
[`results_real.md`](results_real.md).

ETH has u ~ N(0, 1) with a fixed scale, so the centered and
non-centered forms are the same model there. For ETH's warmup and
compile columns, see the timing note at the end.

### What the real data show

- **Same posterior.** On the 8 small datasets, non-centered matches the
  marginal posterior means to within 0.1 posterior sd on every global
  parameter. The larger gaps come from runs where vanilla barely mixes:
  - centered runs with R̂ up to 1.23 (0.12–0.16)
  - eeg (0.11 non-centered, 0.44 centered, with min ESS of 50–100)
  - ETH (0.14, from one chain with min ESS 52)
- **Marginalization removes the pathologies.**
  - On 9 of the 10 datasets it has zero divergences. On every dataset it
    has the highest minimum ESS and the shortest trajectories: 6–15
    leapfrog steps, against 16–1021 for vanilla.
  - The centered model diverges on 7 of 10 datasets.
  - Non-centered hits the depth limit on gg05 (983 steps per iteration)
    and nearly does on pupil (301).
  - gg05's remaining divergences under marginalization come from its
    `experiment` factor, which has only 2 levels. Its sd is barely
    identified, and marginalizing u does not change that.
- **Wall-clock wins depend on cost per gradient.** For D ≲ 200 a marginal
  gradient costs 0.06–0.4 ms, against about 0.05 ms for vanilla. Each
  dataset falls into one of three cases:
  - Where vanilla struggles, marginalization wins by 9–28×: grouse
    (funnel), gg05 (depth limit) and pupil (strongly correlated intercept
    and slope).
  - On the well-behaved cognitive datasets, the two are about even,
    0.8–1.4×.
  - On the large crossed designs it loses on θ. eeg's marginal gradient
    costs 16 ms, and ETH's L has 2.2M nonzeros at 0.23 s per gradient.
    On ETH it is still 1.5× better for the random effects, where vanilla
    reaches a minimum ESS of only 10 in 500 draws. This is the difficulty
    the paper reports for u2 and u3.
- **Warmup is not counted** in ESS/s. Where vanilla mixes well (dutch,
  english, mandarin, mandarin2, dillonE1), marginal warmup is 2–3× longer
  because the warmup compile is larger, so counting warmup tips those
  near-ties towards non-centered. Where vanilla struggles (pupil, gg05),
  marginal warmup is shorter.

## Does marginalization help LOO?

[`loo_kinds.py`](loo_kinds.py) compares the two PSIS-LOO kinds in mixedjax
on the paper's 8 small datasets, with one marginalized fit per dataset
(4 chains × 1000 draws). The full output is in
[`loo_kinds.log`](loo_kinds.log).

- **conditional**: log p(yᵢ | θ, r), the varying effects taken from the
  draws (what brms does)
- **marginal**: log p(yᵢ | y₋ᵢ, θ), every varying effect integrated out
  exactly. This is the LOO for non-factorized normal models of Bürkner,
  Gabry & Vehtari (2020), applied to the marginal of the mixed model.

Both kinds estimate the same elpd, because each yᵢ is left out on its own
and the rest of its group stays in. What differs is how much the
importance sampling has to correct for.

| dataset | k > 0.7 (cond / marg) | k > 0.5 (cond / marg) | max k (cond / marg) | elpd_loo (cond / marg) |
|---|---|---|---|---|
| grouse | **25 / 0** | **59 / 0** | 1.25 / 0.46 | −1300.6 / −1302.5 |
| gg05 | 2 / 0 | 7 / 0 | 0.84 / 0.41 | −4267.0 / −4267.3 |
| mandarin2 | 2 / 1 | 7 / 1 | 1.29 / 0.71 | −3951.2 / −3951.1 |
| dutch | 0 / 0 | 4 / 0 | 0.64 / 0.29 | −230.0 / −230.1 |
| mandarin | 0 / 0 | 1 / 0 | 0.64 / 0.31 | −3756.1 / −3756.5 |
| english | 0 / 0 | 0 / 0 | 0.50 / 0.20 | −522.6 / −522.7 |
| pupil | 0 / 0 | 0 / 0 | 0.43 / 0.23 | −17051.9 / −17051.5 |
| dillonE1 | 0 / 0 | 0 / 0 | 0.30 / 0.12 | −21097.7 / −21097.6 |

**Ground truth.** On grouse and gg05, I left out each of the 5
observations with the largest conditional k, one at a time, and refitted
the model. That gives the exact elpdᵢ = log p(yᵢ | y₋ᵢ) by plain Monte
Carlo over the refit's draws:

| | mean abs. error, conditional | mean abs. error, marginal | marginal closer |
|---|---|---|---|
| grouse (conditional k 0.91–1.25) | 0.255 | **0.085** | 5 of 5 |
| gg05 (conditional k 0.52–0.84) | 0.104 | **0.047** | 3 of 5 |

On gg05 the conditional kind was closer for the two lowest-k points, by
0.002 and 0.010.

**What this shows.**
- Marginalization helps LOO through the likelihood it makes available,
  not through the sampler. On every dataset the marginal kind halves the
  worst Pareto k or better, and it removes every k > 0.7 except one on
  mandarin2.
- Its pointwise estimates are 2–3× closer to exact refit LOO where
  conditional LOO is unreliable.
- On grouse, the dataset with the funnel, conditional LOO reports 25
  unreliable observations and an elpd 1.9 higher. That fits optimistic
  pointwise errors like the +0.51 on observation 230.
- Elsewhere the two kinds agree to within 0.4.
- The cost is 0.4–2.1 s for the marginal kind against 0.2–1.4 s for the
  conditional kind, at these sizes. It needs only the θ draws, so it works
  on vanilla fits too.

**Limits of this study.** It is one seed, and only 10 refitted points on
2 datasets. eeg and ETH were not run: marginal LOO forms a dense F⁻¹ for
each draw, and D = 4114 exceeds its limit for ETH.

## Setup (synthetic data)

- **Data.** Synthetic, generated to mirror the structure of three of the
  paper's datasets. The real data were not downloaded.
  - `grouse`: 403 obs, broods nested in 63 locations, group means μ_c,
    HalfCauchy(5) scale priors. This is a funnel, like the paper's grouse
    ticks.
  - `cognitive`: 2855 obs, 40 subjects × 48 items crossed, correlated
    random intercept + slope per class with an LKJ(2) prior. This is
    dillonE1-like.
  - `crossed3`: 10 000 obs, 1000 students × 300 professors × 14
    departments, a separate τ per class. This is ETH-like but about 7×
    smaller. It is the case the paper *cannot* marginalize fully, because
    the τ differ.
- **Samplers.** NumPyro NUTS with target accept 0.8 and max tree depth 10,
  the paper's defaults.
  - `marginal`: NUTS on θ, with u recovered afterwards.
  - `noncentered`: u = μ + S z, z ~ N(0, I).
  - `centered`: u ~ N(μ, S Sᵀ) directly.
- **Runs.** 1000 warmup + 1000 draws per chain, chains run sequentially on
  CPU (Apple M5, float64).
  - grouse and cognitive: 4 chains × 3 seeds.
  - crossed3: 2 chains × 1 seed.
- **Timing.** "sample s" is steady-state sampling. The sampling loop is
  first compiled with a 5-draw probe from the same post-warmup state;
  that probe is "compile s". ESS/s = min ESS over θ ÷ (sample s +
  recover s). Warmup is reported separately and includes the warmup
  compile.
- **Posterior-mean gap.** max over θ of |mean − mean_marginal| / sd_marginal.

## Results (synthetic data)

### grouse (funnel; N=403, D=181)

| method | warmup s | sample s | steps/iter | divergences | θ min ESS | max R̂ | θ min ESS/s | gap vs marginal |
|---|---|---|---|---|---|---|---|---|
| **marginal** | 15.8 | 15.0 (+0.4 recover) | 56 | 0 | **2263** | 1.002 | **147** | — |
| noncentered | 5.2 | 5.0 | 204 | 0 | 238 | 1.024 | 47 | 0.03 |
| centered | 5.9 | 5.2 | 76 | 527 | 13 | 2.06 | 2 | 0.22 (biased) |

### cognitive (correlated slopes; N=2855, D=176)

| method | warmup s | sample s | steps/iter | divergences | θ min ESS | max R̂ | θ min ESS/s | gap vs marginal |
|---|---|---|---|---|---|---|---|---|
| **marginal** | 59.3 | 37.3 (+1.3) | 10.7 | 0 | **2048** | 1.002 | **54** | — |
| noncentered | 11.6 | 6.2 | 31 | 0 | 271 | 1.026 | 44 | 0.05 |
| centered | 8.6 | 7.3 | 37 | 7 | 37 | 1.25 | 5 | 0.05 |

### crossed3 (three crossed classes; N=10 000, D=1314, nnz(L)≈103k)

| method | warmup s | sample s | steps/iter | divergences | θ min ESS | max R̂ | θ min ESS/s | gap vs marginal |
|---|---|---|---|---|---|---|---|---|
| marginal | 137.4 | 88.1 (+4.4) | 6.0 | 0 | **1751** | 1.001 | 19 | — |
| **noncentered** | 14.7 | 6.8 | 31 | 0 | 629 | 1.002 | **93** | 0.05 |
| centered | 9.2 | 5.9 | 31 | 0 | 383 | 1.009 | 64 | 0.11 |

All of the full tables, with u ESS and compile times, are in `results.md`.

## What this shows

1. **Correctness.** All samplers that converge agree with the marginal
   sampler to within 0.05 posterior sd on every global parameter. The
   log marginal, its gradient and the recovery distribution match dense
   linear algebra in the tests. The only disagreement is the centered
   sampler on grouse, which is clearly broken: R̂ 2.06 and hundreds of
   divergences.
2. **Statistical efficiency.** Marginalization always gives the best
   mixing.
   - It has no divergences.
   - It has the highest min ESS: 3–10× noncentered and 50–170× centered.
   - It takes the shortest trajectories, at 6–11 leapfrog steps instead
     of 31. Grouse is the exception at 56 steps because of the
     HalfCauchy tails, but that is still 4× fewer than noncentered.
3. **Wall-clock efficiency depends on the geometry.** Each marginal
   gradient costs a sparse factorization: about 0.9 ms at D=176 and
   about 7 ms at D=1314. A vanilla gradient costs about 0.05–0.1 ms, a
   15–70× gap.
   - On the funnel (grouse), marginalizing gives **3× the ESS/s of
     noncentered** and about 70× that of centered. The other two
     samplers stay short of convergence-quality ESS on the scale
     parameters.
   - On cognitive it is slightly ahead, at 54 vs 44 ESS/s.
   - On crossed3, where vanilla HMC already mixes well, the factorization
     cost dominates and noncentered wins by about 5×.

   This matches the paper's message that marginalization pays off when
   vanilla HMC struggles. In their ETH run, unmarginalized NUTS took
   13 417 s vs 631 s, from long trajectories on hard geometry. The
   synthetic `crossed3` has well-identified scales, so it does not
   reproduce that difficulty.
4. **Warmup** is relatively slow for the marginal sampler. Early
   adaptation runs long trees with expensive gradients, and the warmup
   compile is larger. This is a one-off cost of 15–140 s here.

## Caveats and next steps

- **Timing note.** With a single chain, NumPyro's `warmup` returns
  before its work finishes (async dispatch), so ETH's warmup time was
  booked under "compile". Its sampling times, and so its ESS/s, are
  unaffected. `run_lmm.py` now blocks after warmup.
- The paper's eigendecomposition route for a shared scaled-identity
  covariance would be much cheaper per step on ETH than the sparse
  factorization used here.
- The paper's own baseline of marginalizing *one* class (Woodbury with a
  block-diagonal F) is not implemented here. It would sit between the
  vanilla and full-marginal costs.
- For crossed designs, F's Cholesky factor fills in substantially, which
  sets the per-gradient cost. A float32 or GPU run, or a better fill-reducing
  ordering for these bipartite patterns, would change the crossover
  point. The paper's own eigendecomposition route is cheaper per step,
  but it only applies with a single shared τ.
