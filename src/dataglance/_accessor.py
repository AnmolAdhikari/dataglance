"""df.glance: every dataglance function as a pandas accessor."""
from __future__ import annotations

import pandas as pd

from . import _compare, _describe, _rows


@pd.api.extensions.register_dataframe_accessor("glance")
class GlanceAccessor:
    """``df.glance.describe()``, ``df.glance.middle()``, ``df.glance.rows()`` and friends."""

    def __init__(self, df: pd.DataFrame):
        self._df = df

    def __call__(self, n: int = 3):
        """``df.glance()``: first, middle and last rows together."""
        return _rows.peek(self._df, n)

    def describe(self, columns=None, **kw):
        return _describe.describe(self._df, columns, **kw)

    def middle(self, n: int = 5, *, by=None):
        return _rows.middle(self._df, n, by=by)

    def at(self, q=(0, 0.25, 0.5, 0.75, 1), n: int = 1):
        return _rows.at(self._df, q, n)

    def spread(self, n: int = 10):
        return _rows.spread(self._df, n)

    def peek(self, n: int = 3):
        return _rows.peek(self._df, n)

    def rows(self, n=None, **kw):
        return _rows.rows(self._df, n, **kw)

    def compare(self, by, **kw):
        return _compare.compare(self._df, by, **kw)


@pd.api.extensions.register_series_accessor("glance")
class SeriesGlanceAccessor:
    """``s.glance.describe()``, ``s.glance.middle()`` ..."""

    def __init__(self, s: pd.Series):
        self._s = s

    def __call__(self, n: int = 3):
        return _rows.peek(self._s, n)

    def describe(self, **kw):
        return _describe.describe(self._s, **kw)

    def middle(self, n: int = 5):
        return _rows.middle(self._s, n)

    def at(self, q=(0, 0.25, 0.5, 0.75, 1), n: int = 1):
        return _rows.at(self._s, q, n)

    def spread(self, n: int = 10):
        return _rows.spread(self._s, n)
