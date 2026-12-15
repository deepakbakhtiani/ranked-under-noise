"""Encoding with fixed bounds so every row has norm <= sqrt(3)."""
import math
import numpy as np
import pandas as pd

# age in [0,1] + sex in {0,1} + at most one county indicator = 1 -> norm <= sqrt(3)
DATA_NORM = math.sqrt(3)


def indicator_counties(cfg):
    return [c for c in cfg["counties"] if c != cfg["reference_county"]]


def _encode_frame(age, sex, county, cfg):
    f = cfg["features"]
    age_s = np.clip((np.asarray(age, float) - f["age_min"]) / (f["age_max"] - f["age_min"]), 0, 1)
    sex_c = pd.Series(sex).map(f["sex_codes"]).to_numpy(float)
    county = np.asarray(county)
    dummies = np.column_stack([(county == c).astype(float) for c in indicator_counties(cfg)])
    return np.column_stack([age_s, sex_c, dummies])


def encode(df, cfg):
    X = _encode_frame(df["age"], df["sex"], df["county"], cfg)
    return X, df["ed_visit"].to_numpy(int)


def reference_rows(cfg):
    """One row per county: the reference patient placed in each county, in config order."""
    rp = cfg["reference_patient"]
    n = len(cfg["counties"])
    return _encode_frame([rp["age"]] * n, [rp["sex"]] * n, cfg["counties"], cfg)
