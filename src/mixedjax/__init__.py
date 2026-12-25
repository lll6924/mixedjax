"""mixedjax: brms-style Bayesian linear mixed models in JAX / NumPyro,
with an optional switch to integrate the varying effects out of HMC
(exactly, via a differentiable sparse Cholesky of the Woodbury matrix).

    import mixedjax as mj
    f = mj.fit("rt ~ cond + (1 + cond | subj) + (1 + cond | item)", df,
               family="lognormal", marginalize=True)
    print(f)
"""

import jax as _jax

# The marginal likelihood subtracts two large quadratic forms; float32 loses
# too much precision for N in the thousands, so enable float64 on import.
_jax.config.update("jax_enable_x64", True)

from .formula import parse_formula
from .marginal import GaussianMarginal
from .model import MixedModel, fit, half_student_t, flat
from .results import Fit
from .loo import loo_compare, loo_from_loglik, psis, LOO

__all__ = ["fit", "MixedModel", "Fit", "parse_formula", "GaussianMarginal",
           "half_student_t", "flat", "loo_compare", "loo_from_loglik", "psis", "LOO"]
