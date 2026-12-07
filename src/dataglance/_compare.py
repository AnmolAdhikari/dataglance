"""compare(): how every column differs between groups, with effect sizes and honest p-values."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ._describe import _fmt, _short
from ._infer import infer_kind, null_token_mask, numeric_view


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * q[order]))
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


def _hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return math.nan
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return math.nan
    return (a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9))


def _cramers_v(tab: np.ndarray) -> float:
    n = tab.sum()
    if n == 0 or min(tab.shape) < 2:
        return math.nan
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    return math.sqrt(chi2 / (n * (min(tab.shape) - 1)))


@dataclass
class Comparison:
    table: pd.DataFrame          # one row per (column, what): group values, effect, p, p_adj
    by: object
    groups: list
    alpha: float

    @property
    def differences(self) -> pd.DataFrame:
        """Only the differences that survive the Holm correction, biggest effect first."""
        t = self.table[self.table["p_adj"] <= self.alpha]
        return t.sort_values("effect_size", key=lambda s: -s.abs())

    def __repr__(self) -> str:
        sig = self.differences
        lines = [f"dataglance compare by {self.by!r}: {len(self.groups)} groups "
                 f"({', '.join(f'{_short(g, 18)} n={k:,}' for g, k in self.groups)})",
                 f"{len(sig)} of {len(self.table)} comparisons differ (Holm-adjusted p <= {self.alpha:g})", ""]
        for _, r in sig.head(15).iterrows():
            lines.append(f"[DIFF] {r['column']} ({r['what']}): {r['summary']}  "
                         f"[{r['effect']} {r['effect_size']:+.2f}, p_adj {r['p_adj']:.2g}]")
        same = self.table[(self.table["p_adj"] > self.alpha) & (self.table["what"] == "values")]["column"].tolist()
        if same:
            lines.append("")
            lines.append("[SAME] no evidence of a difference for: " + ", ".join(map(str, same[:20]))
                         + (" ..." if len(same) > 20 else ""))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        from ._render import compare_html
        return compare_html(self)


def compare(df: pd.DataFrame, by, *, alpha: float = 0.05, min_group: int = 5) -> Comparison:
    """Compare every column across the groups in column ``by``.

    For numbers: group means, a Welch t-test (two groups) or one-way ANOVA (more), and Hedges' g or eta squared;
    for skewed numbers (long tails, outliers): group medians, a Mann-Whitney or Kruskal-Wallis test, and the
    rank-biserial correlation or epsilon squared.
    For categories: the most common value per group, a chi-squared test and Cramér's V. For every column: whether
    values are missing more often in some groups. All p-values are Holm-adjusted together, so testing many columns
    does not produce false discoveries.
    """
    if by not in df.columns:
        raise KeyError(f"{by!r} is not a column")
    g = df[by].astype("string").str.strip()
    counts = g.value_counts()
    keep = counts[counts >= min_group].index
    if len(keep) < 2:
        raise ValueError(f"need at least two groups with {min_group}+ rows in {by!r}")
    groups = [(k, int(counts[k])) for k in keep]
    mask = g.isin(keep).fillna(False).to_numpy()
    rows = []
    for c in df.columns:
        if c == by:
            continue
        s = df[c][mask]
        gg = g[mask].to_numpy()
        kind = infer_kind(df[c])
        miss = (s.isna().to_numpy() | null_token_mask(s))
        x = numeric_view(s, kind)
        if kind in ("number", "number as text", "number", "boolean") and x.notna().sum() >= 2 * min_group:
            parts = [x[(gg == k) & x.notna().to_numpy()].to_numpy(dtype=float, na_value=np.nan) for k, _ in groups]
            parts_ok = [p for p in parts if len(p) >= 2]
            allv = np.concatenate(parts) if parts else np.array([])
            skewed = len(allv) >= 8 and np.ptp(allv) > 0 and abs(float(stats.skew(allv))) > 1
            if len(parts_ok) == len(parts) and skewed:
                # long tails or outliers: compare medians with a rank test, which one wild value cannot swamp
                meds = [float(np.median(q)) for q in parts]
                if len(parts) == 2:
                    res = stats.mannwhitneyu(parts[1], parts[0], alternative="two-sided")
                    p = res.pvalue
                    eff, ename = 2 * res.statistic / (len(parts[0]) * len(parts[1])) - 1, "r_rb"
                else:
                    h, p = stats.kruskal(*parts)
                    eff, ename = (h - len(parts) + 1) / (len(allv) - len(parts)), "eps²"
                summ = ", ".join(f"{_short(k, 14)} {_fmt(m)}" for (k, _), m in zip(groups, meds, strict=True))
                rows.append(dict(column=c, what="values", summary="median " + summ, effect=ename,
                                 effect_size=float(eff), p=float(p)))
            elif len(parts_ok) == len(parts):
                means = [p.mean() for p in parts]
                if len(parts) == 2:
                    p = stats.ttest_ind(parts[0], parts[1], equal_var=False).pvalue
                    eff, ename = _hedges_g(parts[1], parts[0]), "g"
                else:
                    p = stats.f_oneway(*parts).pvalue
                    allv = np.concatenate(parts)
                    ss_b = sum(len(q) * (q.mean() - allv.mean()) ** 2 for q in parts)
                    ss_t = ((allv - allv.mean()) ** 2).sum()
                    eff, ename = (ss_b / ss_t if ss_t > 0 else math.nan), "eta²"
                summ = ", ".join(f"{_short(k, 14)} {_fmt(m)}" for (k, _), m in zip(groups, means, strict=True))
                rows.append(dict(column=c, what="values", summary="mean " + summ, effect=ename,
                                 effect_size=float(eff), p=float(p)))
        elif kind in ("category", "boolean", "constant") and (~miss).sum() >= 2 * min_group:
            v = s.astype("string").str.strip()[~miss]
            tab = pd.crosstab(gg[~miss], v.to_numpy())
            tab = tab.loc[[k for k, _ in groups if k in tab.index]]
            if tab.shape[0] >= 2 and tab.shape[1] >= 2 and tab.shape[1] <= 50:
                p = stats.chi2_contingency(tab.to_numpy())[1]
                eff = _cramers_v(tab.to_numpy())
                top = tab.sum().idxmax()
                shares = (tab[top] / tab.sum(axis=1))
                summ = f"share {top!r}: " + ", ".join(f"{_short(k, 14)} {shares[k]:.0%}" for k in tab.index)
                rows.append(dict(column=c, what="values", summary=summ, effect="V", effect_size=float(eff),
                                 p=float(p)))
        if miss.any() and not miss.all():
            tab = pd.crosstab(gg, miss)
            if tab.shape == (len(groups), 2):
                p = stats.chi2_contingency(tab.to_numpy())[1]
                rates = tab[True] / tab.sum(axis=1)
                summ = "missing " + ", ".join(f"{_short(k, 14)} {rates[k]:.0%}" for k, _ in groups if k in rates)
                rows.append(dict(column=c, what="missingness", summary=summ, effect="V",
                                 effect_size=float(_cramers_v(tab.to_numpy())), p=float(p)))
    table = pd.DataFrame(rows, columns=["column", "what", "summary", "effect", "effect_size", "p"])
    table["p_adj"] = _holm(table["p"].to_numpy()) if len(table) else []
    return Comparison(table=table, by=by, groups=groups, alpha=alpha)
