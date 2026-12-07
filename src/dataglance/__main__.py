"""Command line: python -m dataglance data.csv [--rows] [--middle N] [--by COLUMN]"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import compare, describe, middle, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dataglance", description="See all of a table, not just its top and bottom.")
    ap.add_argument("path", help="a .csv, .tsv, .xlsx, .parquet or .json file")
    ap.add_argument("--sep", default=None, help="column separator for text files (default: guess)")
    ap.add_argument("--rows", action="store_true", help="also show the rows worth looking at")
    ap.add_argument("--middle", type=int, default=0, metavar="N", help="also show N rows from the middle")
    ap.add_argument("--by", default=None, help="also compare every column across the groups of this column")
    a = ap.parse_args(argv)
    p = a.path.lower()
    if p.endswith((".xlsx", ".xls")):
        df = pd.read_excel(a.path)
    elif p.endswith(".parquet"):
        df = pd.read_parquet(a.path)
    elif p.endswith(".json"):
        df = pd.read_json(a.path)
    else:
        df = pd.read_csv(a.path, sep=a.sep, engine="python" if a.sep is None else "c")
    g = describe(df)
    print(g)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        if a.middle:
            print("\nmiddle rows:\n", middle(df, a.middle), sep="")
        if a.rows:
            print("\nrows worth looking at:\n", rows(df), sep="")
    if a.by:
        print()
        print(compare(df, a.by))
    return 1 if any(f.severity == "fix" for f in g.all_flags) else 0


if __name__ == "__main__":
    sys.exit(main())
