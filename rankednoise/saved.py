"""Read the paper's saved experiment from outputs/. No patient data needed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def _out(cfg):
    return Path(cfg["output_dir"])


def cohort_total(cfg):
    return int(json.loads((_out(cfg) / "audit.json").read_text())["cohort_size"])


def county_sizes(cfg):
    b = pd.read_csv(_out(cfg) / "baseline_counties.csv")
    return b.set_index("county")["eligible_adults"].astype(int)


def load_bootstrap(cfg):
    return pd.read_csv(_out(cfg) / "fits_bootstrap.csv")


def exact_matches(fits, counties, reference, k):
    """Runs whose top k equals the reference set, in any order: (matches, runs)."""
    f = fits.dropna(subset=counties)
    hit = f[counties].apply(lambda r: set(r.nlargest(k).index) == set(reference), axis=1)
    return int(hit.sum()), int(len(f))


def paper_comparison(cfg, eps=2.0, k=3):
    base = pd.read_csv(_out(cfg) / "baseline_counties.csv").sort_values("nonprivate_rank")
    counties, ref = list(base["county"]), list(base.head(k)["county"])
    b = load_bootstrap(cfg)
    nonpriv = b[b["kind"] == "boot_nonprivate"]
    dp = b[(b["kind"] == "boot_dp") & np.isclose(b["epsilon"], eps)]
    return {"cohort": cohort_total(cfg),
            "nonprivate": exact_matches(nonpriv, counties, ref, k),
            "dp": exact_matches(dp, counties, ref, k)}
