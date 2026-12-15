"""Turns raw fit logs into the paper's tables and the review worksheet."""
import numpy as np
import pandas as pd
from . import metrics as M


def nonprivate_scores(fits, counties):
    return fits.loc[fits["kind"] == "nonprivate", counties].iloc[0]


def summary_by_epsilon(fits, cfg, k=None):
    k = k or cfg["shortlist_k"]
    C = cfg["counties"]
    np_s = nonprivate_scores(fits, C)
    ref_top = M.top_k(np_s, k)
    rows = []
    for eps, g in fits[fits["kind"] == "dp"].groupby("epsilon"):
        ok = g.dropna(subset=C)
        ov = M.overlap_with(ok, C, ref_top, k)
        gap, _, _ = M.cutoff_gap(ok, np_s, k)
        rows.append({"epsilon": eps, "k": k, "fits": len(g), "failed": int(g[C[0]].isna().sum()),
                     "not_converged": int((~g["converged"]).sum()),
                     "mean_overlap": ov.mean(), "share_identical_list": (ov == k).mean(),
                     "median_cutoff_gap_pp": gap.median(), "share_cutoff_swapped": (gap < 0).mean()})
    return pd.DataFrame(rows)


def worksheet(fits, cfg, epsilon, county_sizes, k=None):
    """County comparison table that flags near-ties instead of implying a clear winner."""
    k = k or cfg["shortlist_k"]
    C = cfg["counties"]
    np_s = nonprivate_scores(fits, C)
    order = M.ranking(np_s)
    dp = fits[(fits["kind"] == "dp") & np.isclose(fits["epsilon"], epsilon)].dropna(subset=C)
    freq = M.selection_frequency(dp, C, k)
    t = pd.DataFrame({
        "county": order,
        "nonprivate_rank": range(1, len(order) + 1),
        "nonprivate_score_pct": [np_s[c] * 100 for c in order],
        "dp_median_score_pct": [dp[c].median() * 100 for c in order],
        "dp_score_spread_pp": [(dp[c].quantile(.95) - dp[c].quantile(.05)) * 100 for c in order],
        "dp_shortlist_frequency": [freq[c] for c in order],
        "people_in_county": [int(county_sizes.get(c, 0)) for c in order],
    })
    kth = np_s[order[k - 1]]
    near = (abs(t["nonprivate_score_pct"] - kth * 100) < cfg["near_tie_pp"]) | t["dp_shortlist_frequency"].between(0.1, 0.9)
    t["flag"] = np.where(near, "Near-tie: review alongside neighboring counties", "")
    return t
