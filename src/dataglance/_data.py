"""A realistic messy table for trying dataglance: a district school survey with every common problem planted."""
from __future__ import annotations

import numpy as np
import pandas as pd

DISTRICTS = {"Kathmandu": "Valley", "Lalitpur": "Valley", "Bhaktapur": "Valley", "Kaski": "Hill", "Gorkha": "Hill",
             "Palpa": "Hill", "Jumla": "Mountain", "Humla": "Mountain", "Mugu": "Mountain", "Morang": "Terai",
             "Jhapa": "Terai", "Kailali": "Terai"}


def make_example(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """A survey of ``n`` students with problems hidden in the *middle* of the table, where head() never looks.

    Planted: spelling variants ("Kathmandu" / "kathmandu "), ages heaped on 0 and 5, income -999 codes,
    "N/A" and "-" in the exam score (so it is stored as text), exam dates stored as text with two typos in the
    future, a constant column, duplicated rows, a far outlier in distance, and a "Total" row.
    """
    rng = np.random.default_rng(seed)
    names = list(DISTRICTS)
    district = rng.choice(names, n, p=np.array([12, 7, 5, 8, 6, 5, 4, 3, 3, 9, 8, 7]) / 77)
    region = np.array([DISTRICTS[d] for d in district])
    remote = np.isin(region, ["Mountain"]).astype(float)
    age = np.clip(np.round(rng.normal(15.5, 1.3, n)), 12, 20)
    female = rng.random(n) < 0.5
    income = np.round(rng.lognormal(3.4 - 0.5 * remote, 0.55, n), 1)              # thousand rupees a month
    distance = np.round(rng.gamma(1.6, 1.3 + 2.5 * remote, n), 1)                 # km to school
    study = np.clip(np.round(rng.normal(2.2, 0.9, n), 1), 0, 6)                    # hours a day
    raw = 42 + 6 * study + 0.15 * income - 1.4 * distance - 6 * remote + rng.normal(0, 9, n)
    score = np.clip(np.round(raw), 0, 100)
    days = rng.integers(0, 12, n)
    exam_date = (pd.Timestamp("2026-03-16") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
    exam_date = exam_date.to_numpy(dtype=object)

    df = pd.DataFrame({
        "student_id": np.arange(100001, 100001 + n),
        "district": district.astype(object),
        "region": region,
        "gender": np.where(female, "female", "male"),
        "age": age,
        "income": income,
        "distance_km": distance,
        "study_hours": study,
        "exam_date": exam_date,
        "exam_score": score.astype(int).astype(str).astype(object),
        "passed": score >= 40,
        "school_year": "2082/83",
    }).copy(deep=True)                                             # own, writable arrays (pandas 3 copy-on-write)
    mid = slice(n // 3, 2 * n // 3)                                # problems live in the middle third
    m = np.zeros(n, dtype=bool)
    m[mid] = True
    pick = lambda p: m & (rng.random(n) < p)                       # noqa: E731
    df.loc[pick(0.06) & (df.district == "Kathmandu"), "district"] = "kathmandu "
    df.loc[pick(0.04) & (df.district == "Kaski"), "district"] = "KASKI"
    rounded = pick(0.35)
    df.loc[rounded, "age"] = np.round(df.loc[rounded, "age"] / 5) * 5
    df.loc[pick(0.05), "income"] = -999
    df.loc[pick(0.03), "exam_score"] = "N/A"
    df.loc[pick(0.02), "exam_score"] = "-"
    df.loc[pick(0.02), "study_hours"] = np.nan
    future = np.flatnonzero(m)[[5, 17]]
    df.loc[future, "exam_date"] = ["2062-03-20", "2062-03-21"]     # Bikram Sambat years typed in an AD column
    far = np.flatnonzero(m)[40]
    df.loc[far, "distance_km"] = 850.0                             # metres typed in a km column
    dups = df.iloc[np.flatnonzero(m)[60:63]]
    df = pd.concat([df, dups], ignore_index=True)
    total = {c: np.nan for c in df.columns}
    total.update(student_id=np.nan, district="Total", income=float(df["income"][df["income"] > 0].sum()),
                 distance_km=float(df["distance_km"].sum()), study_hours=float(df["study_hours"].sum()),
                 school_year="2082/83")
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    df["student_id"] = df["student_id"].astype("Int64")
    df["passed"] = df["passed"].astype("boolean")                 # stays True/False on every pandas version
    return df
