"""describe(): one honest summary line for every column, whatever its type, plus the problems worth fixing."""
from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from ._infer import (
    hashable,
    infer_kind,
    is_texty,
    null_token_mask,
    numeric_view,
    parse_dates,
    sentinel_values,
    to_number,
)

SEVERITY = {"fix": 0, "check": 1, "note": 2}


@dataclass
class Flag:
    column: object          # column name, or None for the whole table
    code: str
    severity: str           # fix | check | note
    message: str
    rows: list = field(default_factory=list)

    def __str__(self) -> str:
        where = "table" if self.column is None else self.column if isinstance(self.column, str) else repr(self.column)
        return f"[{self.severity.upper():5}] {where}: {self.message}"


@dataclass
class ColumnGlance:
    column: object
    kind: str
    n: int
    n_missing: int                      # real NaN / None
    n_hidden: int                       # "N/A", "-", -999 ... (also missing, just disguised)
    n_unique: int
    top: list                           # [(value, count), ...]
    hist: list                          # bar heights for the sparkline (0..1)
    stats: dict                         # kind-specific numbers
    flags: list

    @property
    def missing(self) -> int:
        return self.n_missing + self.n_hidden

    @property
    def pct_missing(self) -> float:
        return self.missing / self.n if self.n else 0.0


# ---------------------------------------------------------------- helpers
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, (pd.Timestamp, _dt.date)):
        return str(v)[:10] if not isinstance(v, pd.Timestamp) or v == v.normalize() else str(v)[:16]
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer() and abs(v) < 1e15):
        return f"{int(v):,}"
    a = abs(float(v))
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:.1f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".") if a < 10 else f"{v:.1f}"
    if a == 0:
        return "0"
    return f"{v:.3g}"


def _short(v, width: int = 24) -> str:
    s = str(v)
    return s if len(s) <= width else s[: width - 1] + "…"


def _hist(x: np.ndarray, bins: int = 12) -> list:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return []
    lo, hi = np.percentile(x, [0.5, 99.5]) if len(x) > 50 else (x.min(), x.max())
    if hi <= lo:
        return [1.0]
    h, _ = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    return list(h / h.max())


def _mean_ci(x: np.ndarray):
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else math.nan, math.nan, math.nan
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))
    t = float(stats.t.ppf(0.975, n - 1))
    return m, m - t * se, m + t * se


def _variants(txt: pd.Series, limit: int = 3) -> list:
    """Values that differ only in case or spaces: [('Kathmandu', ['Kathmandu', 'kathmandu ', 'KATHMANDU'], n), ...]"""
    raw = txt.dropna().astype("string")
    norm = raw.str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
    out = []
    for key, grp in raw.groupby(norm.to_numpy()):
        spell = grp.value_counts()
        if len(spell) > 1 and key not in ("",):
            out.append((spell.index[0], [str(s) for s in spell.index[:4]], int(spell.sum())))
    out.sort(key=lambda t: -t[2])
    return out[:limit] if limit else out


def _heaping(x: np.ndarray):
    """Digit preference: whole numbers ending in 0 or 5 are more common than their neighbours (rounded or guessed
    ages, weights, minutes). Each multiple of 5 is compared with the values just below and above it."""
    x = x[np.isfinite(x)]
    if len(x) < 100 or not np.all(x == np.round(x)) or np.ptp(x) < 8:
        return None
    if np.all(np.mod(x, 5) == 0):
        return None
    xi = x.astype(np.int64)
    lo, hi = int(xi.min()), int(xi.max())
    counts = pd.Series(xi).value_counts()
    heap = near = 0
    for m in range(lo + 1, hi):
        if m % 5:
            continue
        c0, cl, cr = counts.get(m, 0), counts.get(m - 1, 0), counts.get(m + 1, 0)
        heap += c0
        near += cl + cr
    if heap + near < 30:
        return None
    ratio = heap / max(near / 2, 1e-9)
    p = stats.binomtest(int(heap), int(heap + near), 1 / 3, alternative="greater").pvalue
    if ratio >= 1.5 and p < 1e-4:
        share = float(np.mean(np.mod(xi, 5) == 0))
        return share, p, ratio
    return None


# ---------------------------------------------------------------- one column
def _glance_column(s: pd.Series, col, today: pd.Timestamp) -> ColumnGlance:
    n = len(s)
    kind = infer_kind(s)
    nan_mask = s.isna().to_numpy()
    tok_mask = null_token_mask(s) & ~nan_mask
    flags: list[Flag] = []
    st: dict = {}
    hist: list = []

    hidden_desc = []
    if tok_mask.any():
        vc = s[tok_mask].astype("string").value_counts()
        hidden_desc += [f"{v!r} ×{c}" for v, c in vc.items()]
    n_hidden = int(tok_mask.sum())

    x = numeric_view(s, kind)
    if kind in ("number", "number as text", "id"):
        raw_num = to_number(s.mask(tok_mask)) if kind == "number as text" else (
            s.astype(float) if pd.api.types.is_numeric_dtype(s) else to_number(s))
        codes = sentinel_values(raw_num)
        if codes:
            n_hidden += sum(codes.values())
            hidden_desc += [f"{_fmt(c)} ×{k}" for c, k in codes.items()]
            m_raw, m_clean = float(raw_num.mean()), float(x.mean())
            st["sentinel_shift"] = (m_clean, m_raw)
    if hidden_desc:
        msg = f"{n_hidden:,} hidden missing value{'s' if n_hidden != 1 else ''}: {', '.join(hidden_desc[:5])}"
        if "sentinel_shift" in st:
            msg += f"; they pull the mean from {_fmt(st['sentinel_shift'][0])} to {_fmt(st['sentinel_shift'][1])}"
        rows = list(s.index[tok_mask][:20])
        flags.append(Flag(col, "hidden_missing", "fix", msg, rows))

    valid_mask = ~nan_mask & ~tok_mask
    valid = s[valid_mask]
    n_unique = int(valid.nunique(dropna=True))
    as_text = is_texty(s) or kind in ("boolean", "category")
    vc = valid.astype("string").value_counts() if as_text else valid.value_counts()
    top = [(k, int(v)) for k, v in vc.head(3).items()]

    missing = int(nan_mask.sum()) + n_hidden
    if n and missing / n >= 0.5 and kind != "empty":
        flags.append(Flag(col, "mostly_missing", "check", f"{missing / n:.0%} of values are missing"))

    if kind == "empty":
        flags.append(Flag(col, "empty", "fix", "the column has no values at all: drop it"))
    elif kind == "constant":
        flags.append(Flag(col, "constant", "check", f"every value is {_short(top[0][0])!r}: it carries no information"))

    if kind in ("number", "number as text", "id", "boolean") and x.notna().any():
        v = x.dropna().to_numpy(dtype=float, na_value=np.nan)
        m, lo, hi = _mean_ci(v)
        q = np.percentile(v, [0, 25, 50, 75, 100])
        st.update(mean=m, ci_low=lo, ci_high=hi, sd=float(v.std(ddof=1)) if len(v) > 1 else math.nan,
                  min=q[0], q25=q[1], median=q[2], q75=q[3], max=q[4],
                  zeros=int((v == 0).sum()), negatives=int((v < 0).sum()))
        hist = _hist(v)
        if kind in ("number", "number as text") and len(v) >= 8:
            skew = float(stats.skew(v, bias=False)) if np.ptp(v) > 0 else 0.0
            st["skew"] = skew
            iqr = q[3] - q[1]
            if iqr > 0:
                if skew > 1 and q[0] >= 0:                     # long right tail: judge on a log scale
                    lv = np.log1p(v)
                    l1, l3 = np.percentile(lv, [25, 75])
                    far = (lv < l1 - 3 * (l3 - l1)) | (lv > l3 + 3 * (l3 - l1))
                    st["outlier_scale"] = "log"
                else:
                    far = (v < q[1] - 3 * iqr) | (v > q[3] + 3 * iqr)
                st["outliers"] = int(far.sum())
                if far.any():
                    idx = x.dropna().index[far]
                    ex = ", ".join(_fmt(a) for a in sorted(set(v[far]), key=lambda a: -abs(a - q[2]))[:3])
                    flags.append(Flag(col, "outliers", "check",
                                      f"{int(far.sum())} far outlier{'s' if far.sum() > 1 else ''} (beyond 3×IQR"
                                      f"{' on a log scale' if st.get('outlier_scale') == 'log' else ''}): {ex}",
                                      list(idx[:20])))
            if abs(skew) > 2:
                flags.append(Flag(col, "skewed", "note",
                                  f"very skewed (skewness {skew:.1f}): the median ({_fmt(q[2])}) describes it better "
                                  f"than the mean ({_fmt(m)})"))
            hp = _heaping(v)
            if hp:
                flags.append(Flag(col, "heaping", "check",
                                  f"values ending in 0 or 5 are {hp[2]:.1f}× as common as their neighbours "
                                  f"({hp[0]:.0%} of all values): many look rounded or guessed (digit preference)"))
    if kind == "number as text":
        txt = valid.astype("string").str.strip()
        odd = txt[~txt.str.fullmatch(r"[-+]?(\d+(\.\d*)?|\.\d+)")]
        ex = ", ".join(repr(str(e)) for e in odd.drop_duplicates().head(3))
        flags.append(Flag(col, "number_as_text", "fix",
                          "numbers stored as text" + (f" (e.g. {ex})" if ex else "") +
                          ": pandas cannot average or sort them as numbers", list(odd.index[:20])))
    if kind in ("date", "date as text"):
        d = (s if kind == "date" else parse_dates(s.mask(tok_mask)))
        dv = d.dropna().sort_values()
        if len(dv):
            st.update(min=dv.iloc[0], max=dv.iloc[-1], span_days=int((dv.iloc[-1] - dv.iloc[0]).days))
            if len(dv) > 2:
                gaps = dv.diff().dropna()
                j = int(np.argmax(gaps.to_numpy()))
                st["largest_gap_days"] = int(gaps.iloc[j].days)
                st["largest_gap_from"] = dv.iloc[j]
            hist = _hist(dv.astype("int64").to_numpy(dtype=float, na_value=np.nan) / 8.64e13)
            tz = getattr(dv.dt, "tz", None)
            now = today.tz_localize(tz) if tz is not None else today
            future = dv[dv > now]
            if len(future):
                flags.append(Flag(col, "future_dates", "check", f"{len(future)} date(s) in the future, latest "
                                  f"{_fmt(future.max())}", list(future.index[:20])))
        if kind == "date as text":
            flags.append(Flag(col, "date_as_text", "fix", "dates stored as text: convert with pd.to_datetime "
                              "to sort, filter and do date arithmetic"))
    if kind in ("category", "text", "boolean", "id") and is_texty(s):
        txt = valid.astype("string")
        lens = txt.str.len()
        st.update(len_min=int(lens.min()) if len(lens) else 0, len_median=float(lens.median()) if len(lens) else 0,
                  len_max=int(lens.max()) if len(lens) else 0)
        if kind != "text":
            counts = vc.to_numpy(dtype=float, na_value=np.nan)
            hist = list(counts[:12] / counts.max()) if len(counts) else []
    if is_texty(s) and kind not in ("empty",):
        txt = valid.astype("string")
        spaced = txt != txt.str.strip()
        if spaced.any():
            ex = ", ".join(repr(str(e)) for e in txt[spaced].drop_duplicates().head(3))
            flags.append(Flag(col, "spaces", "fix", f"{int(spaced.sum())} value(s) with leading or trailing spaces "
                              f"(e.g. {ex})", list(txt.index[spaced.to_numpy()][:20])))
        if kind in ("category", "boolean", "constant"):
            for main, spellings, k in _variants(txt):
                flags.append(Flag(col, "variants", "fix", f"{main!r} is written {len(spellings)} ways: "
                                  + ", ".join(repr(x) for x in spellings) + f" ({k} rows)"))
        types = valid.map(lambda v: type(v).__name__).value_counts()
        types = types[~types.index.isin(["str", "NAType"])]
        if len(types) and pd.api.types.is_object_dtype(s) and (valid.map(lambda v: isinstance(v, str))).any():
            flags.append(Flag(col, "mixed_types", "check", "mixed Python types: text plus "
                              + ", ".join(f"{t} ×{c}" for t, c in types.items())))
    if kind == "category" and n_unique > 1 and len(valid) >= 100:
        share = top[0][1] / len(valid)
        if share >= 0.99:
            flags.append(Flag(col, "nearly_constant", "note", f"{share:.1%} of values are {_short(top[0][0])!r}"))

    return ColumnGlance(column=col, kind=kind, n=n, n_missing=int(nan_mask.sum()), n_hidden=n_hidden,
                        n_unique=n_unique, top=top, hist=hist, stats=st, flags=flags)


# ---------------------------------------------------------------- whole table
_TOTAL_RE = re.compile(r"\b(?:grand\s*)?(?:sub)?totals?\b|^all$|^sum$|^overall$|जम्मा|कुल", re.IGNORECASE)


def find_totals(df: pd.DataFrame, kinds: dict) -> list:
    """Rows labelled like "Total" whose numbers are the sums (or the maxima) of the other rows."""
    nums = {c: numeric_view(df[c], k) for c, k in kinds.items() if k in ("number", "number as text")}
    found = []
    if not nums or len(df) < 4:
        return found
    for c, k in kinds.items():
        if k not in ("category", "id", "text") or not is_texty(df[c]):
            continue
        lab = df[c].astype("string").str.strip()
        hits = lab.str.contains(_TOTAL_RE, na=False).to_numpy()
        for pos in np.flatnonzero(hits):
            matches = checked = 0
            for x in nums.values():
                v = x.iloc[pos]
                if pd.isna(v):
                    continue
                others = x.drop(x.index[pos]).sum(skipna=True)
                checked += 1
                matches += abs(v - others) <= 0.02 * max(abs(others), 1e-9) or (
                    v == x.max() and v >= 0.3 * (others + v))
            if checked and matches / checked >= 0.5:
                found.append((df.index[pos], c, str(lab.iloc[pos])))
        if found:
            break
    return found


def _table_flags(df: pd.DataFrame, cols: list) -> list:
    flags = []
    n = len(df)
    if n:
        try:
            dup = df.duplicated(keep="first")
        except TypeError:                       # unhashable cells (lists, dicts)
            dup = df.astype(str).duplicated(keep="first")
        if dup.any():
            flags.append(Flag(None, "duplicate_rows", "check", f"{int(dup.sum()):,} row(s) are exact copies of an "
                              "earlier row", list(df.index[dup.to_numpy()][:20])))
    # identical columns
    seen = {}
    for c in df.columns:
        try:
            key = pd.util.hash_pandas_object(df[c], index=False).sum()
        except TypeError:
            continue
        if key in seen and df[c].equals(df[seen[key]]):
            flags.append(Flag(None, "duplicate_columns", "note", f"columns {seen[key]!r} and {c!r} hold identical "
                              "values"))
        else:
            seen.setdefault(key, c)
    # near-duplicate numeric columns
    num = {c.column: numeric_view(df[c.column], c.kind) for c in cols if c.kind in ("number", "number as text")}
    nums = [k for k, v in num.items() if v.notna().sum() >= 10 and v.nunique() > 2]
    if 2 <= len(nums) <= 60:
        cm = pd.DataFrame({k: num[k] for k in nums}).corr()
        for a_i, a in enumerate(nums):
            for b in nums[a_i + 1:]:
                r = cm.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.995:
                    flags.append(Flag(None, "redundant", "note", f"{a!r} and {b!r} move together (r = {r:+.3f}): "
                                      "one may be a copy or a rescaling of the other"))
    return flags


class Glance:
    """What describe() returns. Print it, show it in a notebook, or use .to_frame() and .flags."""

    def __init__(self, df: pd.DataFrame, columns: list, table_flags: list, name: str | None = None):
        self._df = df
        self.columns = columns
        self.table_flags = table_flags
        self.name = name
        self.n_rows, self.n_cols = df.shape
        self.totals_rows: list = []

    @property
    def all_flags(self) -> list:
        out = list(self.table_flags)
        for c in self.columns:
            out += c.flags
        return sorted(out, key=lambda f: SEVERITY[f.severity])

    @property
    def flags(self) -> pd.DataFrame:
        """Every problem found, one row each, most serious first."""
        rows = [{"severity": f.severity, "column": f.column, "check": f.code, "message": f.message,
                 "rows": f.rows} for f in self.all_flags]
        return pd.DataFrame(rows, columns=["severity", "column", "check", "message", "rows"])

    def __getitem__(self, column) -> ColumnGlance:
        for c in self.columns:
            if c.column == column:
                return c
        raise KeyError(column)

    def to_frame(self) -> pd.DataFrame:
        """One row per column with every number describe() computed."""
        rows = []
        for c in self.columns:
            r = {"column": c.column, "type": c.kind, "count": c.n - c.missing, "missing": c.missing,
                 "missing_pct": round(100 * c.pct_missing, 1), "hidden_missing": c.n_hidden, "unique": c.n_unique,
                 "top": c.top[0][0] if c.top else None, "top_count": c.top[0][1] if c.top else None}
            for k in ("mean", "ci_low", "ci_high", "sd", "min", "q25", "median", "q75", "max", "skew", "outliers",
                      "zeros", "negatives", "len_min", "len_median", "len_max", "span_days", "largest_gap_days"):
                r[k] = c.stats.get(k)
            r["issues"] = len(c.flags)
            rows.append(r)
        return pd.DataFrame(rows).set_index("column").dropna(axis=1, how="all")

    def __repr__(self) -> str:
        from ._render import glance_text
        return glance_text(self)

    def _repr_html_(self) -> str:
        from ._render import glance_html
        return glance_html(self)


def describe(df: pd.DataFrame, columns=None, *, today=None, drop_totals: bool = True) -> Glance:
    """Describe every column of ``df``, whatever its type, and list the problems worth fixing.

    Unlike ``DataFrame.describe()``, every column gets a line (numbers, text, categories, dates and booleans
    together), missing values include disguised ones ("N/A", "-", -999 ...), numbers and dates stored as text are
    recognised, each numeric mean comes with its 95% confidence interval, and the report lists problems such as
    totals rows, duplicated rows, spelling variants ("Kathmandu" / "kathmandu "), stray spaces, far outliers and
    rounded or guessed values (digit preference). A totals row ("Total", "Grand Total", "जम्मा") is flagged and,
    unless ``drop_totals=False``, left out of the column summaries so it cannot distort them.
    """
    if isinstance(df, pd.Series):
        df = df.to_frame(name=df.name if df.name is not None else 0)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("describe() needs a pandas DataFrame or Series")
    if columns is not None:
        df = df[list(columns) if not isinstance(columns, (str, int)) else [columns]]
    if df.columns.duplicated().any():
        raise ValueError("the DataFrame has duplicated column names: rename them first")
    df = hashable(df)
    now = pd.Timestamp(today) if today is not None else pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    kinds = {c: infer_kind(df[c]) for c in df.columns}
    totals = find_totals(df, kinds) if drop_totals else []
    work = df.drop(index=[t[0] for t in totals]) if totals else df
    cols = [_glance_column(work[c], c, now) for c in work.columns]
    tflags = [Flag(None, "totals_row", "fix",
                   f"row {i!r} ({lab!r} in {c!r}) is a totals row: its numbers are the sums of the other rows, so it "
                   "doubles every total and distorts every average. It is left out of the summaries below; drop it "
                   "before analysing", [i]) for i, c, lab in totals]
    g = Glance(work, cols, tflags + _table_flags(work, cols))
    g.n_rows = len(df)
    g.totals_rows = [t[0] for t in totals]
    return g
