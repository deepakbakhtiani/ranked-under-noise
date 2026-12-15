from rankednoise import saved as S
from rankednoise.config import load_config


def test_paper_numbers_come_from_saved_files_only():
    r = S.paper_comparison(load_config(), eps=2.0, k=3)
    assert r["cohort"] == 77765
    assert r["nonprivate"] == (46, 200)
    assert r["dp"] == (24, 200)
