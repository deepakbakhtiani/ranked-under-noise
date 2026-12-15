import pytest
from pathlib import Path

pytestmark = pytest.mark.skipif(
    not Path("data/synthea/csv/patients.csv").exists(),
    reason="raw Synthea files are not included in the repo",
)

import numpy as np
from rankednoise.config import load_config
from rankednoise.data import load_cohort
from rankednoise.features import DATA_NORM, encode, reference_rows


def test_each_person_once():
    cfg = load_config()
    df, _ = load_cohort(cfg)
    assert df["person_id"].is_unique


def test_rows_within_data_norm():
    cfg = load_config()
    df, _ = load_cohort(cfg)
    X, _ = encode(df, cfg)
    assert np.linalg.norm(X, axis=1).max() <= DATA_NORM + 1e-12
    assert np.linalg.norm(reference_rows(cfg), axis=1).max() <= DATA_NORM + 1e-12


def test_reference_rows_one_per_county():
    cfg = load_config()
    R = reference_rows(cfg)
    assert R.shape[0] == len(cfg["counties"])
    assert R[:, 2:].sum(axis=1).max() <= 1
