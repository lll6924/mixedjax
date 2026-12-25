"""The paper's real datasets, with the paper's own models and priors.

Data files (`data/rdata/*.rda`) come from the paper's repository,
https://github.com/lll6924/hamiltonian_lme (MIT license), whose
`npr/<name>.py` scripts define the models replicated here:

  eth        InstEval (lme4): 73 421 ratings, students x lecturers x departments,
             u ~ N(0, 1) with *fixed* unit scale, alpha ~ N(0, 5),
             service ~ N(0, 1), sigma ~ HalfNormal(1); max tree depth 12
  grouse     grouseticks (lme4): ticks ~ brood + location (+ means mu_c),
             year + centred height; every scale HalfCauchy(5). As in the
             paper's code, YEAR enters as the number 95/96/97 and TICKS untransformed.
  dillonE1, dutch, eeg, english, gg05, mandarin, mandarin2, pupil:
             maximal models with correlated random intercepts and slopes
             (d = 2) for each grouping factor, LKJ(1) correlations.
             LogNormal likelihoods are modelled as Normal on log y (the
             Jacobian is a constant, so the posterior is identical).

Not included: `stroop`, whose noise scale itself has random effects, so
Sigma_y is not sigma^2 I and that class cannot be marginalized.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lmm import GroupClass, LMMData

RDATA = Path(__file__).parent / "data" / "rdata"


def _read(file, key):
    import pyreadr
    return pyreadr.read_r(str(RDATA / file))[key]


def _codes(col):
    """sklearn LabelEncoder equivalent (sorted unique labels -> 0..k-1)."""
    vals = np.asarray(col.astype(str) if hasattr(col, "astype") else col)
    uniq, inv = np.unique(vals, return_inverse=True)
    return inv, len(uniq)


def _slope_classes(names_groups, t):
    """Correlated intercept + slope (Z = [1, t]) per grouping factor."""
    Z = np.stack([np.ones_like(t), t], 1)
    out = []
    for name, col in names_groups:
        g, k = _codes(col)
        out.append(GroupClass(name, g, Z, k))
    return out


def _cognitive(name, groups, t, y, *, log_y, alpha, beta, sigma, tau):
    """alpha + beta t + sum_c (u_c0 + u_c1 t); alpha/beta are (loc, scale)."""
    t = np.asarray(t, float)
    y = np.log(np.asarray(y, float)) if log_y else np.asarray(y, float)
    X = np.stack([np.ones_like(t), t], 1)
    classes = _slope_classes(groups, t)
    for c in classes:
        c.tau_prior = ("halfnormal", tau)
    return LMMData(name, y, X, classes,
                   beta_loc=(alpha[0], beta[0]), beta_scale=(alpha[1], beta[1]),
                   sigma_prior=("halfnormal", sigma), lkj_conc=1.0)


def eth():
    df = _read("InstEval.rda", "InstEval")
    y = df["y"].astype(float).values
    service = df["service"].astype(float).values
    X = np.stack([np.ones_like(y), service], 1)
    one = np.ones((len(y), 1))
    classes = []
    for name, col in (("students", df["s"]), ("lecturers", df["d"]), ("departments", df["dept"])):
        g, k = _codes(col)
        classes.append(GroupClass(name, g, one, k, fixed_tau=1.0))
    return LMMData("eth", y, X, classes, beta_loc=0.0, beta_scale=(5.0, 1.0),
                   sigma_prior=("halfnormal", 1.0), max_tree_depth=12)


def grouse():
    df = _read("grouseticks.rda", "grouseticks")
    y = df["TICKS"].astype(float).values
    year = df["YEAR"].astype(float).values           # 95 / 96 / 97, as in the paper's code
    X = np.stack([year, df["cHEIGHT"].astype(float).values], 1)
    one = np.ones((len(y), 1))
    gb, kb = _codes(df["BROOD"])
    gl, kl = _codes(df["LOCATION"])
    return LMMData("grouse_real", y, X,
                   [GroupClass("broods", gb, one, kb, has_mean=True),
                    GroupClass("locations", gl, one, kl, has_mean=True)],
                   scale_prior="halfcauchy", scale_param=5.0, beta_scale=1.0)


def dillonE1():
    df = _read("df_dillonE1.rda", "df_dillonE1")
    t, _ = _codes(df["int"])                         # high = 0, low = 1
    return _cognitive("dillonE1", [("subjects", df["subj"]), ("items", df["item"])], t, df["rt"],
                      log_y=True, alpha=(0, 10), beta=(0, 5), sigma=5, tau=5)


def dutch():
    df = _read("df_dutch.rda", "df_dutch")
    return _cognitive("dutch", [("subjects", df["subject"]), ("items", df["item"])],
                      df["condition"].astype(float).values, df["NP1"],
                      log_y=False, alpha=(0, 10), beta=(0, 5), sigma=5, tau=1)


def english():
    df = _read("df_english.rda", "df_english")
    return _cognitive("english", [("subjects", df["subject"]), ("items", df["item"])],
                      df["condition"].astype(float).values, df["NP1"],
                      log_y=False, alpha=(0, 10), beta=(0, 5), sigma=5, tau=1)


def eeg():
    df = _read("df_eeg_complete.rda", "df_eeg_complete")
    return _cognitive("eeg", [("subjects", df["subj"]), ("items", df["item"])],
                      df["cloze"].astype(float).values, df["n400"],
                      log_y=False, alpha=(0, 10), beta=(0, 10), sigma=50, tau=20)


def gg05():
    df = _read("df_gg05_rc.rda", "df_gg05_rc")
    c, _ = _codes(df["condition"])                   # objgap = 0, subjgap = 1
    t = 1.0 - 2.0 * c
    return _cognitive("gg05", [("subjects", df["subj"]), ("items", df["item"]),
                               ("experiments", df["experiment"])], t, df["RT"],
                      log_y=True, alpha=(0, 10), beta=(0, 5), sigma=5, tau=5)


def mandarin():
    df = _read("df_gibsonwu.rda", "df_gibsonwu")
    c, _ = _codes(df["type"])                        # obj-ext = 0, subj-ext = 1
    return _cognitive("mandarin", [("subjects", df["subj"]), ("items", df["item"])], c - 0.5,
                      df["rt"], log_y=True, alpha=(0, 10), beta=(0, 5), sigma=5, tau=5)


def mandarin2():
    df = _read("df_gibsonwu2.rda", "df_gibsonwu2")
    c, _ = _codes(df["condition"])
    return _cognitive("mandarin2", [("subjects", df["subj"]), ("items", df["item"])], c - 0.5,
                      df["rt"], log_y=True, alpha=(0, 10), beta=(0, 5), sigma=5, tau=5)


def pupil():
    df = _read("df_pupil_complete.rda", "df_pupil_complete")
    return _cognitive("pupil", [("subjects", df["subj"])], df["load"].astype(float).values,
                      df["p_size"], log_y=False, alpha=(1000, 500), beta=(0, 100),
                      sigma=1000, tau=1000)


LOADERS = dict(eth=eth, grouse_real=grouse, dillonE1=dillonE1, dutch=dutch, eeg=eeg,
               english=english, gg05=gg05, mandarin=mandarin, mandarin2=mandarin2, pupil=pupil)


def load(name: str) -> LMMData:
    return LOADERS[name]()
