"""lme4 / brms style model formulas and their design matrices.

Supported syntax
----------------
    y ~ 1 + x + f + x:f + a*b            fixed effects (``a*b`` = a + b + a:b)
    y ~ 0 + x    or   y ~ x - 1          no intercept
    (1 + x | g)                          correlated varying intercept and slope
    (1 + x || g)                         uncorrelated (one class per term)
    (0 + x | g)                          varying slope only
    (1 | g1:g2)                          interaction of grouping factors
    (1 | g1/g2)                          nesting: (1 | g1) + (1 | g1:g2)

Numeric columns enter as they are; string / categorical / boolean columns
use treatment contrasts (first level = reference, levels sorted unless
the column is a pandas Categorical). Rows with a missing value in any
used column are dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

Term = tuple  # tuple of variable names; () never appears (intercept is a flag)


@dataclass
class TermSet:
    intercept: bool
    terms: list = field(default_factory=list)       # list[Term]

    def variables(self):
        return {v for t in self.terms for v in t}


@dataclass
class GroupTerm:
    effects: TermSet
    group: tuple                                    # grouping factor(s), joined by ':'
    correlated: bool = True

    @property
    def group_name(self) -> str:
        return ":".join(self.group)


@dataclass
class Formula:
    response: str
    fixed: TermSet
    groups: list                                    # list[GroupTerm]
    text: str = ""

    def variables(self):
        vs = {self.response} | self.fixed.variables()
        for g in self.groups:
            vs |= g.effects.variables() | set(g.group)
        return vs


def _split_top(s: str, sep: str):
    """Split on `sep` outside parentheses."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append(cur)
            cur = ""
            i += len(sep)
            continue
        cur += ch
        i += 1
    out.append(cur)
    return [p.strip() for p in out]


_NAME = re.compile(r"^[A-Za-z_.][A-Za-z0-9_.]*$")


def _check_name(v: str, text: str) -> str:
    if not _NAME.match(v):
        raise ValueError(f"cannot parse {v!r} in formula {text!r} "
                         "(use plain column names; transform columns beforehand)")
    return v


def _parse_terms(rhs: str, text: str) -> TermSet:
    rhs = re.sub(r"-\s*1\b", "+ 0", rhs)
    if "-" in rhs:
        raise ValueError(f"only '- 1' is supported for term removal: {text!r}")
    intercept = True
    terms: list = []
    for part in _split_top(rhs, "+"):
        if part == "":
            continue
        if part == "1":
            intercept = True
        elif part == "0":
            intercept = False
        elif "*" in part:
            vs = [_check_name(v.strip(), text) for v in part.split("*")]
            for r in range(1, len(vs) + 1):
                for combo in combinations(vs, r):
                    if combo not in terms:
                        terms.append(combo)
        else:
            t = tuple(_check_name(v.strip(), text) for v in part.split(":"))
            if t not in terms:
                terms.append(t)
    return TermSet(intercept, terms)


def parse_formula(text: str) -> Formula:
    if "~" not in text:
        raise ValueError(f"formula needs '~': {text!r}")
    lhs, rhs = (p.strip() for p in text.split("~", 1))
    response = _check_name(lhs, text)
    fixed_parts, groups = [], []
    for part in _split_top(rhs, "+"):
        if part.startswith("(") and part.endswith(")"):
            inner = part[1:-1].strip()
            if "||" in inner:
                eff, grp = _split_top(inner, "||")
                corr = False
            elif "|" in inner:
                eff, grp = _split_top(inner, "|")
                corr = True
            else:                                   # plain parentheses
                fixed_parts.append(inner)
                continue
            effects = _parse_terms(eff, text)
            levels = [g.strip() for g in grp.split("/")]
            for i in range(len(levels)):            # g1/g2 -> g1, g1:g2
                gs = tuple(_check_name(v.strip(), text)
                           for lv in levels[:i + 1] for v in lv.split(":"))
                groups.append(GroupTerm(effects, gs, corr))
        else:
            fixed_parts.append(part)
    fixed = _parse_terms(" + ".join(fixed_parts) if fixed_parts else "1", text)
    return Formula(response, fixed, groups, text)


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------

def _is_numeric(col) -> bool:
    import pandas as pd
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def _levels(col):
    import pandas as pd
    if isinstance(col.dtype, pd.CategoricalDtype):
        present = set(col.dropna().astype(str))
        return [str(c) for c in col.cat.categories if str(c) in present]
    return sorted(set(col.dropna().astype(str)))


def _var_columns(df, var, full_rank_dummies: bool, levels: dict):
    """Columns of one variable. `levels` maps categorical variables to their
    training levels; a variable missing from it is classified (and, if
    categorical, its levels recorded) from `df`."""
    col = df[var]
    if var not in levels:
        levels[var] = None if _is_numeric(col) else _levels(col)
    lv = levels[var]
    if lv is None:
        return [var], [np.asarray(col, float)]
    vals = np.asarray(col.astype(str))
    unknown = set(vals) - set(lv)
    if unknown:
        raise ValueError(f"{var}: levels {sorted(unknown)[:5]} were not in the training data")
    use = lv if full_rank_dummies else lv[1:]
    return [f"{var}{x}" for x in use], [(vals == x).astype(float) for x in use]


def design(df, ts: TermSet, levels: dict | None = None):
    """(N, p) matrix and column names for a TermSet.

    Pass the same `levels` dict when building the training design and any
    later design for new data, so categorical coding stays identical."""
    levels = {} if levels is None else levels
    names, cols = [], []
    if ts.intercept:
        names.append("Intercept")
        cols.append(np.ones(len(df)))
    first_factor_full = not ts.intercept
    for t in ts.terms:
        parts = []
        for v in t:
            is_cat = (levels[v] is not None) if v in levels else not _is_numeric(df[v])
            full = first_factor_full and len(t) == 1 and is_cat
            if full:
                first_factor_full = False
            parts.append(_var_columns(df, v, full, levels))
        for combo in product(*[list(zip(n, c)) for n, c in parts]):
            names.append(":".join(n for n, _ in combo))
            cols.append(np.prod([c for _, c in combo], axis=0))
    X = np.stack(cols, 1) if cols else np.zeros((len(df), 0))
    return X, names


def group_labels(df, group: tuple):
    lab = df[group[0]].astype(str).to_numpy().astype(str)
    for g in group[1:]:
        lab = np.char.add(np.char.add(lab, ":"), df[g].astype(str).to_numpy().astype(str))
    return lab


def group_index(df, group: tuple, levels: list | None = None):
    """Integer codes and level labels of a (possibly combined) factor.
    With training `levels`, unseen labels get code -1."""
    lab = group_labels(df, group)
    if levels is None:
        lv, codes = np.unique(lab, return_inverse=True)
        return codes, [str(x) for x in lv]
    index = {x: i for i, x in enumerate(levels)}
    return np.array([index.get(x, -1) for x in lab], dtype=np.int64), levels
