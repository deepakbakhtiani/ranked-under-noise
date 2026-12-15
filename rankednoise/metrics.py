"""Decision-level measures: who makes the shortlist, how often, and how close the cutoff is."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .models import fit


def ranking(scores: pd.Series):
    """Highest score first. Exact ties broken alphabetically so results are reproducible."""
    df = scores.rename("s").reset_index()
    df.columns = ["county", "s"]
    return df.sort_values(["s", "county"], ascending=[False, True])["county"].tolist()


def top_k(scores: pd.Series, k):
    return set(ranking(scores)[:k])


def overlap_with(fits: pd.DataFrame, counties, reference_top, k):
    """For each fit: how many of the reference top-k counties it also put in its top k."""
    return fits[counties].apply(lambda r: len(top_k(r, k) & reference_top), axis=1)


def selection_frequency(fits: pd.DataFrame, counties, k):
    """Share of fits in which each county lands in the top k."""
    hits = fits[counties].apply(lambda r: pd.Series({c: c in top_k(r, k) for c in counties}), axis=1)
    return hits.mean().sort_values(ascending=False)


def cutoff_gap(fits: pd.DataFrame, nonprivate_scores: pd.Series, k):
    """Signed gap, in percentage points, between the nonprivate k-th and (k+1)-th counties,
    measured in each fit. Negative means those two counties swapped places."""
    order = ranking(nonprivate_scores)
    inside, outside = order[k - 1], order[k]
    return (fits[inside] - fits[outside]) * 100, inside, outside


def moves(fits: pd.DataFrame, counties, reference_top, k):
    """Counties moving onto and off the list, reported separately."""
    on, off = {}, {}
    for _, r in fits[counties].iterrows():
        t = top_k(r, k)
        for c in t - reference_top:
            on[c] = on.get(c, 0) + 1
        for c in reference_top - t:
            off[c] = off.get(c, 0) + 1
    n = len(fits)
    return ({c: v / n for c, v in on.items()}, {c: v / n for c, v in off.items()})


def brier_cv(X, y, cfg, epsilon=None, seed=0):
    skf = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    scores = []
    for i, (tr, te) in enumerate(skf.split(X, y)):
        model, _, err = fit(X[tr], y[tr], cfg, epsilon, seed + i)
        if model is None:
            continue
        p = model.predict_proba(X[te])[:, 1]
        scores.append(np.mean((p - y[te]) ** 2))
    return float(np.mean(scores)) if scores else float("nan")
