"""Work out what a column really holds, whatever pandas thinks its dtype is."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

# text that people type when there is no value
NULL_TOKENS = frozenset({
    "", "na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "---", "?", "??", ".", "missing", "unknown",
    "not available", "not known", "#n/a", "#na", "#value!", "#div/0!", "undefined", "blank", "empty",
    "नभएको", "थाहा छैन", "उपलब्ध छैन", "छैन",
})
# numbers that people type when there is no value
SENTINELS = (-999999, -99999, -9999, -999, -99, -9, 999, 9999, 99999, 999999)

_NUM_RE = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?$")


_DEVANAGARI = str.maketrans("०१२३४५६७८९", "0123456789")


def to_number(s: pd.Series) -> pd.Series:
    """Parse numbers written as text: strips spaces, thousands commas and a trailing percent sign, and reads
    Devanagari digits (१२३) as well as Western ones."""
    t = s.astype("string").str.strip().str.translate(_DEVANAGARI).str.replace(",", "", regex=False)
    t = t.str.replace(r"^([-+]?[0-9.]+)\s*%$", r"\1", regex=True)
    return pd.to_numeric(t, errors="coerce")


def is_texty(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or isinstance(
        s.dtype, pd.CategoricalDtype)


def null_token_mask(s: pd.Series) -> np.ndarray:
    """True where a text cell is a typed-in "no value" ("N/A", "-", "  ", "unknown" ...)."""
    if not is_texty(s):
        return np.zeros(len(s), dtype=bool)
    norm = s.astype("string").str.strip().str.casefold()
    return norm.isin(NULL_TOKENS).fillna(False).to_numpy(dtype=bool)


def sentinel_values(x: pd.Series, min_count: int = 2) -> dict[float, int]:
    """Numeric codes like -999 or 9999 that sit far outside the other values."""
    v = x.dropna().astype(float)
    if len(v) < 10:
        return {}
    found = {}
    for code in SENTINELS:
        k = int((v == code).sum())
        if k < min_count:
            continue
        rest = v[v != code]
        if len(rest) < 5:
            continue
        q1, q3 = np.percentile(rest, [25, 75])
        iqr = max(q3 - q1, 1e-12)
        if code < q1 - 3 * iqr or code > q3 + 3 * iqr:
            found[float(code)] = k
    return found


def _looks_date(s: pd.Series) -> bool:
    v = s.dropna().astype("string").str.strip()
    v = v[v != ""]
    if len(v) < 5 or v.str.len().median() < 6:
        return False
    sample = v.sample(min(len(v), 300), random_state=0)
    if to_number(sample).notna().mean() > 0.5:      # plain numbers are not dates
        return False
    if not sample.str.contains(r"\d", regex=True).mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.9


def parse_dates(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(s, errors="coerce")


def infer_kind(s: pd.Series) -> str:
    """One of: empty, constant, boolean, number, number as text, date, date as text, id, category, text."""
    valid = s[~s.isna().to_numpy() & ~null_token_mask(s)]
    if len(valid) == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    n_unique = valid.nunique(dropna=True)
    if n_unique == 1:
        return "constant"
    if pd.api.types.is_numeric_dtype(s):
        if n_unique == 2 and set(pd.unique(valid.astype(float))) <= {0.0, 1.0}:
            return "boolean"
        if _id_like(valid, n_unique):
            return "id"
        return "number"
    if pd.api.types.is_object_dtype(s) and not valid.map(lambda v: isinstance(v, str)).any():
        # an object column that holds only Python numbers or bools (e.g. after concat with a NaN row)
        num = pd.to_numeric(valid, errors="coerce")
        if num.notna().all():
            if n_unique == 2 and set(num.astype(float).unique()) <= {0.0, 1.0}:
                return "boolean"
            return "id" if _id_like(num, n_unique) else "number"
    if not is_texty(s):
        return "category"
    txt = valid.astype("string").str.strip()
    if n_unique == 2 and set(txt.str.casefold().unique()) <= {"yes", "no", "true", "false", "y", "n", "t", "f"}:
        return "boolean"
    parsed = to_number(txt)
    if parsed.notna().mean() >= 0.9 and parsed.notna().sum() >= 3:
        return "id" if _id_like(parsed.dropna(), parsed.nunique()) and txt.str.len().median() >= 6 else "number as text"
    if _looks_date(txt):
        return "date as text"
    if n_unique == len(valid) and len(valid) > 20:
        return "id" if txt.str.len().median() <= 20 and not txt.str.contains(" ").mean() > 0.5 else "text"
    if txt.str.len().mean() > 40 or (n_unique > 50 and n_unique > 0.5 * len(valid)):
        return "text"
    return "category"


def _id_like(v: pd.Series, n_unique: int) -> bool:
    if len(v) <= 20 or n_unique < 0.98 * len(v):
        return False
    try:
        f = v.astype(float)
    except (TypeError, ValueError):
        return True
    if not bool((f == f.round()).all()):
        return False
    # a name like "id", "code", "roll_no" settles it; otherwise an ID runs densely (1001, 1002, ...), while
    # counts such as population are all different too but spread over a wide range
    if _ID_NAME.search(str(v.name or "")):
        return True
    return bool(f.max() - f.min() + 1 <= 3 * len(f))


_ID_NAME = re.compile(r"(^|[^a-z])(id|ids|code|key|no|roll|serial|uuid)([^a-z]|$)", re.I)


def numeric_view(s: pd.Series, kind: str) -> pd.Series:
    """The column as floats, with typed-in "no value" tokens and sentinel codes treated as missing."""
    if kind == "number as text":
        x = to_number(s.mask(null_token_mask(s)))
    elif kind in ("number", "id", "boolean") and pd.api.types.is_numeric_dtype(s):
        x = s.astype(float)
    elif kind in ("number", "id", "boolean") and pd.api.types.is_object_dtype(s):
        x = pd.to_numeric(s, errors="coerce").astype(float)
    else:
        return pd.Series(np.nan, index=s.index, dtype=float)
    codes = sentinel_values(x)
    return x.mask(x.isin(list(codes))) if codes else x


def hashable(df: pd.DataFrame) -> pd.DataFrame:
    """A view of ``df`` where cells holding lists, dicts, sets or arrays are shown as text, so they can be counted."""
    bad = []
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna()
            if len(sample) and sample.map(lambda v: isinstance(v, (list, dict, set, np.ndarray))).any():
                bad.append(c)
    if not bad:
        return df
    out = df.copy()
    for c in bad:
        out[c] = df[c].map(lambda v: v if not isinstance(v, (list, dict, set, np.ndarray)) else repr(v))
    return out
