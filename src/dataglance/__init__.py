"""dataglance: see all of a pandas DataFrame, not just the top and the bottom.

    import dataglance as dg
    dg.describe(df)          # every column, every type, with the problems worth fixing
    dg.middle(df)            # the rows head() and tail() never show
    dg.rows(df)              # the fewest rows that show everything worth seeing, with a reason for each
    dg.compare(df, by="g")   # how every column differs between groups, with honest p-values

Importing dataglance also adds ``df.glance``: ``df.glance()``, ``df.glance.describe()``, ``df.glance.rows()`` ...
"""
from . import _accessor  # noqa: F401  (registers df.glance)
from ._compare import Comparison, compare
from ._data import make_example
from ._describe import ColumnGlance, Flag, Glance, describe
from ._infer import infer_kind
from ._rows import at, middle, peek, rows, spread

__version__ = "0.1.0"
__all__ = ["describe", "middle", "at", "spread", "peek", "rows", "compare", "make_example", "infer_kind",
           "Glance", "ColumnGlance", "Flag", "Comparison", "__version__"]
