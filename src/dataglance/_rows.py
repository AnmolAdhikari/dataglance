"""Rows beyond head() and tail(): the middle, any position, an even spread, and the rows worth looking at."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._infer import hashable, infer_kind, is_texty, null_token_mask, numeric_view, sentinel_values, to_number


def _check(df):
    if isinstance(df, pd.Series):
        return df.to_frame()
    if not isinstance(df, pd.DataFrame):
        raise TypeError("expected a pandas DataFrame or Series")
    return df


def middle(df, n: int = 5, *, by=None):
    """The ``n`` rows around the middle of ``df``.

    With ``by=column``, the rows around the median of that column instead (the typical rows, not the extremes).
    """
    frame = _check(df)
    if n <= 0 or len(frame) == 0:
        return df.iloc[:0]
    if by is not None:
        key = frame[by]
        x = numeric_view(key, infer_kind(key))
        if x.notna().sum() == 0:
            order = key.astype("string").sort_values(kind="mergesort").index
        else:
            order = x.dropna().sort_values(kind="mergesort").index
        pos = [frame.index.get_loc(i) for i in order]
        mid = len(pos) // 2
        start = max(0, min(mid - n // 2, len(pos) - n))
        picked = pos[start:start + n]
        return df.iloc[picked]
    mid = len(frame) // 2
    start = max(0, min(mid - n // 2, len(frame) - n))
    return df.iloc[start:start + n]


def at(df, q=(0, 0.25, 0.5, 0.75, 1), n: int = 1):
    """Rows at relative positions ``q`` (0 = first row, 0.5 = middle, 1 = last), ``n`` rows at each."""
    frame = _check(df)
    if len(frame) == 0:
        return df.iloc[:0]
    qs = [q] if np.isscalar(q) else list(q)
    if any(not 0 <= v <= 1 for v in qs):
        raise ValueError("positions q must be between 0 and 1")
    picked = []
    for v in qs:
        centre = int(np.floor(v * (len(frame) - 1) + 0.5))
        start = max(0, min(centre - n // 2, len(frame) - n))
        for p in range(start, min(start + n, len(frame))):
            if p not in picked:
                picked.append(p)
    return df.iloc[picked]


def spread(df, n: int = 10):
    """``n`` rows spread evenly from the first to the last, so you see every part of the table."""
    frame = _check(df)
    if len(frame) <= n:
        return df
    pos = np.unique(np.round(np.linspace(0, len(frame) - 1, n)).astype(int))
    return df.iloc[pos]


def peek(df, n: int = 3) -> pd.DataFrame:
    """First, middle and last ``n`` rows in one table, labelled, so the middle is never skipped."""
    frame = _check(df)
    if len(frame) <= 3 * n:
        return pd.concat({"all": frame})
    parts = {"first": frame.iloc[:n], "middle": middle(frame, n), "last": frame.iloc[-n:]}
    return pd.concat(parts, names=["part", frame.index.name])


# ---------------------------------------------------------------- rows worth looking at
def _reasons(frame: pd.DataFrame, max_levels: int) -> dict:
    """reason -> list of row positions that would show it (any one is enough)."""
    out: dict[str, list] = {}

    def add(reason, positions):
        positions = [int(p) for p in positions]
        if positions:
            out[reason] = positions

    try:
        dup = frame.duplicated(keep="first").to_numpy()
    except TypeError:
        dup = frame.astype(str).duplicated(keep="first").to_numpy()
    if dup.any():
        add("exact duplicate of an earlier row", np.flatnonzero(dup)[:1])
    for c in frame.columns:
        s = frame[c]
        kind = infer_kind(s)
        name = str(c)
        nan = s.isna().to_numpy()
        tok = null_token_mask(s) & ~nan
        if nan.any():
            add(f"{name} is missing", np.flatnonzero(nan)[:1])
        if tok.any():
            add(f"{name} = {str(s[tok].iloc[0])!r} (a hidden missing value)", np.flatnonzero(tok)[:1])
        if kind in ("number", "number as text"):
            raw = s.astype(float) if pd.api.types.is_numeric_dtype(s) else to_number(s.mask(tok))
            for code in sentinel_values(raw):
                add(f"{name} = {code:g} (a code, not a value)", np.flatnonzero((raw == code).to_numpy())[:1])
            x = numeric_view(s, kind).to_numpy(dtype=float, na_value=np.nan)
            ok = np.isfinite(x)
            if ok.sum() >= 2 and np.nanmax(x) > np.nanmin(x):
                add(f"smallest {name}", [int(np.nanargmin(x))])
                add(f"largest {name}", [int(np.nanargmax(x))])
                xv = x[ok]
                y = np.log1p(np.where(ok, x, 0)) if xv.min() >= 0 and pd.Series(xv).skew() > 1 else x
                q1, q3 = np.nanpercentile(y[ok], [25, 75])
                iqr = q3 - q1
                if iqr > 0:
                    far = ok & ((y < q1 - 3 * iqr) | (y > q3 + 3 * iqr))
                    if far.any():
                        worst = np.flatnonzero(far)[np.argmax(np.abs(x[far] - np.nanmedian(x)))]
                        add(f"far outlier in {name}", [worst])
        elif kind in ("date", "date as text"):
            from ._infer import parse_dates
            d = s if kind == "date" else parse_dates(s.mask(tok))
            v = d.to_numpy(dtype="datetime64[ns]")
            ok = ~np.isnat(v)
            if ok.sum() >= 2:
                idx = np.flatnonzero(ok)
                add(f"earliest {name}", [idx[np.argmin(v[ok])]])
                add(f"latest {name}", [idx[np.argmax(v[ok])]])
        elif kind in ("category", "boolean") :
            txt = s.astype("string")
            valid = ~nan & ~tok
            counts = txt[valid].value_counts()
            levels = counts.index if len(counts) <= max_levels else counts.index[-max_levels:]   # the rarest
            for lev in levels:
                pos = np.flatnonzero((txt == lev).fillna(False).to_numpy() & valid)
                label = f"{name} = {str(lev)!r}" + (" (only row)" if counts[lev] == 1 else "")
                add(label, pos[:1] if counts[lev] == 1 else pos)
        elif kind == "text" and is_texty(s):
            lens = s.astype("string").str.len().to_numpy(dtype=float, na_value=np.nan)
            if np.isfinite(lens).sum() >= 2:
                add(f"longest {name}", [int(np.nanargmax(lens))])
                add(f"shortest {name}", [int(np.nanargmin(lens))])
        if is_texty(s) and kind not in ("text", "empty"):
            txt = s.astype("string")
            spaced = (txt != txt.str.strip()).fillna(False).to_numpy()
            if spaced.any():
                add(f"{name} has stray spaces", np.flatnonzero(spaced)[:1])
    return out


def rows(df: pd.DataFrame, n: int | None = None, *, max_levels: int = 6) -> pd.DataFrame:
    """The fewest rows that, together, show everything worth seeing in ``df``.

    Covers the smallest and largest value of every numeric column, the earliest and latest date, every
    category (the rarest ``max_levels`` when there are more), a missing and a hidden-missing value of each
    column, far outliers, codes like -999, stray spaces, duplicated rows and totals rows, using as few rows as
    possible (greedy set cover). Each row comes with a ``why`` column.
    Use ``n`` to cap the number of rows; the rows that explain the most come first.
    """
    orig = _check(df)
    frame = hashable(orig)
    if len(frame) == 0:
        return frame.assign(why=pd.Series(dtype="string"))
    from ._describe import find_totals
    totals = find_totals(frame, {c: infer_kind(frame[c]) for c in frame.columns})
    tot_pos = [frame.index.get_loc(t[0]) for t in totals]
    body = frame.drop(index=[t[0] for t in totals]) if totals else frame
    reasons = _reasons(body, max_levels)
    if totals:                                   # map positions in body back to frame
        keep = [p for p in range(len(frame)) if p not in tot_pos]
        reasons = {r: [keep[p] for p in ps] for r, ps in reasons.items()}
        for (_i, c, lab), p in zip(totals, tot_pos, strict=True):
            reasons[f"a totals row ({lab!r} in {c}): its numbers are the sums of the other rows"] = [p]
    uncovered = set(reasons)
    by_row: dict[int, set] = {}
    for r, ps in reasons.items():
        for p in ps:
            by_row.setdefault(p, set()).add(r)
    chosen: list[tuple[int, list]] = []
    while uncovered and (n is None or len(chosen) < n):
        best = max(by_row, key=lambda p: (len(by_row[p] & uncovered), -p))
        got = by_row[best] & uncovered
        if not got:
            break
        order = [r for r in reasons if r in got]
        chosen.append((best, order))
        uncovered -= got
    chosen.sort(key=lambda t: t[0])
    out = orig.iloc[[p for p, _ in chosen]].copy()
    out["why"] = ["; ".join(rs) for _, rs in chosen]
    return out
