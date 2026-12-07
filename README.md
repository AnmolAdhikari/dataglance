# dataglance

**`head()` shows you the top. `tail()` shows you the bottom. The problem is usually in the middle.**

[![CI](https://github.com/AnmolAdhikari/dataglance/actions/workflows/ci.yml/badge.svg)](https://github.com/AnmolAdhikari/dataglance/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pandas-dataglance.svg)](https://pypi.org/project/pandas-dataglance/)
[![Python](https://img.shields.io/pypi/pyversions/pandas-dataglance.svg)](https://pypi.org/project/pandas-dataglance/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnmolAdhikari/dataglance/blob/main/examples/quickstart.ipynb)

## The story

A district officer is handed a survey of 1,200 students. She runs `df.head()`: ten clean rows. `df.tail()`: ten
more clean rows. `df.describe()`: a tidy table of means. She writes the report.

Rows 400–800 were entered by a different team. They typed `-999` when income was unknown, `N/A` and `-` when a
score was missing, `kathmandu ` with a lowercase k and a trailing space, and some exam dates in the Bikram Sambat
year (2062) instead of 2026. Someone rounded ages to the nearest 5. And the last row of the sheet is **Total**.

`head()` never saw any of it. `describe()` silently skipped the score column (it is text now), averaged the
`-999`s into income, and added the Total row into every mean. Her average income was wrong by more than half.

`dataglance` is the look you should take before you trust a table.

```bash
pip install pandas-dataglance
```

(The package is `pandas-dataglance` on PyPI; you import it as `dataglance`.)

```python
import dataglance as dg

dg.describe(df)     # every column, every type, plus the problems worth fixing
dg.middle(df)       # the rows in the middle, which head() and tail() never show
dg.rows(df)         # the fewest rows that show everything unusual, each with a reason
dg.compare(df, by="region")   # what actually differs between groups (with corrected p-values)
```

## A real table: Nepal census 2011, "District at a glance"

The public district table has 76 rows and 15 columns. `pd.read_csv` loads it without a single warning.

```python
df = pd.read_csv("district_at_glance.csv")
dg.describe(df)
```

```text
dataglance: 76 rows × 15 columns · 13 issues (5 to fix) · 1 totals row left out of the summaries

column                  type            missing  unique  shape         summary
Total population        number                –      75  ▄█▆▂▂▂▂▁      median 268,613 · mean 353,260 (287,968 to 418,552) · range 6,538 to 1,744,240
Percentage of populat…  number as text        –      72  ▂▄▄▄█▄▃▂▂▁▂▁  median 26 · mean 27.7 (24.6 to 30.8) · range 4 to 64.1
Population Density (p…  number                –      68  █▁            median 166 · mean 312.1 (176.4 to 447.8) · range 3 to 4,416
...

[FIX  ] table: row 75 ('Grand Total' in 'District') is a totals row: its numbers are the sums of the other rows, so it
        doubles every total and distorts every average. It is left out of the summaries below; drop it before analysing
[FIX  ] District: 75 value(s) with leading or trailing spaces (e.g. 'Achham ', 'Arghakhanchi ', 'Baglung ')
[FIX  ] Percentage of population in poverty: numbers stored as text (e.g. '64.10%', '26.40%', '29.90%')
[FIX  ] Female ownership of house & land: numbers stored as text (e.g. '5,053', '5,076', '10,523')
[FIX  ] Total absent population: numbers stored as text (e.g. '31,015', '39,929', '42,623')
[CHECK] Household: 1 far outlier (beyond 3×IQR on a log scale): 1,480
[NOTE ] Population Density (person per sq km): very skewed (skewness 5.5): the median (166) describes it better than the mean (312.1)
```

Three findings would have broken any analysis:

- **The Grand Total row.** With it, "average district population" comes out at about 700,000 instead of 353,000.
- **Every district name ends in a space.** `df[df.District == "Achham"]` returns nothing, and a merge with any other
  table of district names matches **zero** rows.
- **Poverty is text.** `df.describe()` leaves that column out completely, so the most important column in the table
  never appears.

`dg.rows(df)` then picks 14 rows out of 76 that, between them, show the extremes of all 15 columns. Kathmandu covers
seven of them alone, Rautahat four (the lowest literacy rates). Manang, with 1,480 households, is the real outlier.

## What is in it

| | what it answers |
|---|---|
| `describe(df)` | What is in every column, of any type? Which problems should I fix first? |
| `middle(df, n=5)` | What do the middle rows look like? With `by="income"`: what does a *typical* row look like? |
| `peek(df, n=3)` | First, middle and last rows together, labelled. Also `df.glance()`. |
| `at(df, q=[.25, .5, .75])` | The rows at any relative position. |
| `spread(df, n=10)` | `n` rows evenly spread over the whole table. |
| `rows(df)` | The fewest rows that show every extreme, every category, every missing and odd value, each with a `why`. |
| `compare(df, by)` | Which columns differ between groups, how much (effect size), and is it more than chance? |

Everything also works as a pandas accessor: `df.glance.describe()`, `df.glance.middle()`, `df.glance.rows()`,
`df.glance.compare("region")`, and `df["age"].glance.describe()` for one column.

### `describe()` versus `DataFrame.describe()`

| | pandas | dataglance |
|---|---|---|
| Columns covered | numbers only (by default) | every column, with its type: number, number as text, date, date as text, category, boolean, id, text, constant, empty |
| Missing values | `NaN` only | also `"N/A"`, `"-"`, `"null"`, `"नभएको"`, and codes like `-999` / `9999` |
| Mean | a number | a number **with its 95% confidence interval** |
| Totals rows | added into every statistic | found and left out |
| Nepali data | – | Devanagari digits (`१७४४२४०`) read as numbers; `जम्मा` / `कुल` totals rows; `नभएको`, `थाहा छैन` read as missing |
| Problems | none | spelling variants, stray spaces, numbers or dates stored as text, future dates, far outliers (log scale for skewed data), rounded values (digit preference), duplicate rows and columns, near-copy columns, mixed types, constant columns |
| In a notebook | a plain table | a table with a small histogram per column and a coloured list of problems |

Every check is a plain statistical rule you can read in the source:

- **far outliers**: beyond 3 × IQR (Tukey's "far out" fence), on a log scale when the column is skewed and positive,
  so long right tails such as income are not flagged;
- **hidden codes**: a value like `-999` that repeats and sits more than 3 × IQR outside the rest;
- **rounding (digit preference)**: each value ending in 0 or 5 is compared with its two neighbours (a binomial test
  against 1/3), so a natural peak at 15 is not a false alarm but ages rounded to 5 are;
- **totals rows**: a label such as "Total", "Grand Total", "Sum" or "जम्मा" *and* numbers equal to the column sums.

### `compare()`

```python
dg.compare(df, by="region")
```

```text
dataglance compare by 'region': 4 groups (Terai n=395, Valley n=351, Hill n=290, Mountain n=167)
5 of 10 comparisons differ (Holm-adjusted p <= 0.05)

[DIFF] passed (values): share 'True': Terai 94%, Valley 93%, Hill 96%, Mountain 60%  [V +0.39, p_adj 4.5e-39]
[DIFF] exam_score (values): mean Terai 57.6, Valley 58.2, Hill 59.0, Mountain 43.5  [eta² +0.17, p_adj 4.4e-46]
[DIFF] distance_km (values): median Terai 1.8, Valley 1.6, Hill 1.6, Mountain 5.3  [eps² +0.14, p_adj 9.7e-37]
[DIFF] income (values): median Terai 30.4, Valley 31.6, Hill 28.1, Mountain 18  [eps² +0.09, p_adj 1.7e-23]

[SAME] no evidence of a difference for: gender, age, study_hours
```

Numeric columns use Welch's t-test or ANOVA (Hedges' g, eta²); skewed columns use medians with Mann-Whitney or
Kruskal-Wallis (rank-biserial, epsilon²); categories use chi-square (Cramér's V). It also checks whether a column is
*missing* more often in one group. All p-values are Holm-corrected, so testing ten columns does not hand you a
false discovery. On random groups, `compare()` reports a difference in about 1 table in 20, as it should.

## Command line

```bash
dataglance survey.csv --rows --middle 5 --by region
```

It exits with status 1 when there is anything to fix, so you can put it in a data pipeline or in CI.

## Try it

```python
df = dg.make_example()   # a Nepal school survey with ten problems hidden in the middle third
dg.describe(df)
```

The [quickstart notebook](examples/quickstart.ipynb) runs in Colab in 30 seconds.

## Part of a series

`dataglance` is part 8 of **Statistics That Lie**, a set of small tools that each catch one way data misleads:
[nacheck](https://github.com/AnmolAdhikari/nacheck) ·
[pandas-mergeguard](https://github.com/AnmolAdhikari/pandas-mergeguard) ·
[simpsonscan](https://github.com/AnmolAdhikari/simpsonscan) ·
[chartaudit](https://github.com/AnmolAdhikari/chartaudit) ·
[gapnet](https://github.com/AnmolAdhikari/gapnet) ·
[cheatcheck](https://github.com/AnmolAdhikari/cheatcheck) ·
[lookcheck](https://github.com/AnmolAdhikari/lookcheck).

Data: Nepal census 2011 "District at a glance" table, via Code for Nepal open data.

MIT licence.
