"""Cohort building: one row per eligible adult, outcome = any ED visit in the window."""
from pathlib import Path
import numpy as np
import pandas as pd


def _window(cfg):
    start = pd.Timestamp(cfg["data"]["window_start"])
    end = start + pd.DateOffset(months=cfg["data"]["window_months"])
    return start, end


def load_synthea(cfg):
    """Build the cohort from Synthea CSV export (patients.csv, encounters.csv)."""
    d = Path(cfg["data"]["synthea_dir"])
    pats = pd.read_csv(d / "patients.csv",
                       usecols=["Id", "BIRTHDATE", "DEATHDATE", "GENDER", "STATE", "COUNTY"])
    enc = pd.read_csv(d / "encounters.csv", usecols=["PATIENT", "START", "ENCOUNTERCLASS"])

    start, end = _window(cfg)
    audit = {"patients_in_file": len(pats)}

    pats["BIRTHDATE"] = pd.to_datetime(pats["BIRTHDATE"])
    pats["DEATHDATE"] = pd.to_datetime(pats["DEATHDATE"])
    pats["county"] = pats["COUNTY"].astype(str).str.replace(" County", "", regex=False).str.strip()

    in_ma = pats["STATE"].eq("Massachusetts") & pats["county"].isin(cfg["counties"])
    alive_at_start = pats["DEATHDATE"].isna() | (pats["DEATHDATE"] > start)
    age = (start - pats["BIRTHDATE"]).dt.days / 365.25
    adult = age >= cfg["features"]["age_min"]
    known_sex = pats["GENDER"].isin(cfg["features"]["sex_codes"].keys())

    cohort = pats[in_ma & alive_at_start & adult & known_sex].copy()
    cohort["age"] = age[cohort.index]
    audit.update({"dropped_not_ma_county": int((~in_ma).sum()),
                  "dropped_dead_before_window": int((in_ma & ~alive_at_start).sum()),
                  "dropped_under_18": int((in_ma & alive_at_start & ~adult).sum())})

    enc["START"] = pd.to_datetime(enc["START"], utc=True).dt.tz_localize(None)
    ed = enc[enc["ENCOUNTERCLASS"].str.lower().eq("emergency")]
    ed = ed.merge(cohort[["Id", "DEATHDATE"]], left_on="PATIENT", right_on="Id")
    stop = ed["DEATHDATE"].where(ed["DEATHDATE"].notna() & (ed["DEATHDATE"] < end), end)
    in_window = (ed["START"] >= start) & (ed["START"] < stop)
    ed_ids = set(ed.loc[in_window, "PATIENT"])

    # Coverage check: people with no encounters of any kind on record are flagged,
    # not silently counted as "no ED use". Review this count before trusting results.
    any_enc = set(enc["PATIENT"])
    cohort["has_any_record"] = cohort["Id"].isin(any_enc)
    audit["no_encounters_on_record"] = int((~cohort["has_any_record"]).sum())

    cohort["ed_visit"] = cohort["Id"].isin(ed_ids).astype(int)
    out = cohort.rename(columns={"Id": "person_id", "GENDER": "sex"})[
        ["person_id", "county", "age", "sex", "ed_visit"]].reset_index(drop=True)
    audit["cohort_size"] = len(out)
    return out, audit


# Rough population-shaped weights for the toy data only. Not real figures.
_TOY_WEIGHTS = {"Middlesex": .23, "Worcester": .12, "Essex": .115, "Suffolk": .115,
                "Norfolk": .10, "Bristol": .085, "Plymouth": .08, "Hampden": .07,
                "Barnstable": .033, "Hampshire": .023, "Berkshire": .018,
                "Franklin": .01, "Dukes": .0025, "Nantucket": .002}


def make_toy(cfg, seed=None):
    """Made-up cohort for a dry run when Synthea output is not ready. Never report these numbers."""
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    n = cfg["toy"]["n_people"]
    counties = cfg["counties"]
    w = np.array([_TOY_WEIGHTS[c] for c in counties]); w /= w.sum()
    county = rng.choice(counties, size=n, p=w)
    effect = dict(zip(counties, rng.normal(0, 0.25, len(counties))))
    age = rng.uniform(18, 95, n)
    sex = rng.choice(["F", "M"], size=n)
    logit = (-1.6 + 1.2 * ((age - 18) / 82 - 0.4) + 0.1 * (sex == "F")
             + np.vectorize(effect.get)(county))
    ed = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df = pd.DataFrame({"person_id": [f"toy{i}" for i in range(n)], "county": county,
                       "age": age, "sex": sex, "ed_visit": ed})
    return df, {"cohort_size": n, "note": "TOY DATA, not for reporting"}


def load_cohort(cfg):
    if cfg["data"]["source"] == "synthea":
        return load_synthea(cfg)
    return make_toy(cfg)


def resample_within_county(df, rng):
    """Bootstrap: same county sizes, people drawn with replacement inside each county."""
    parts = [g.iloc[rng.integers(0, len(g), len(g))] for _, g in df.groupby("county", sort=True)]
    return pd.concat(parts, ignore_index=True)
