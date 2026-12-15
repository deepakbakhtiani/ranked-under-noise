"""Repeated DP fits on the full cohort, plus within-county bootstrap to separate
privacy noise from ordinary sampling variation."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .data import resample_within_county
from .features import encode, reference_rows
from .models import fit


def seeds(base, n):
    return [int(s) for s in np.random.SeedSequence(base).generate_state(n)]


def _row(X, y, cfg, epsilon, seed, sample_id, kind):
    model, converged, err = fit(X, y, cfg, epsilon, seed)
    row = {"kind": kind, "epsilon": epsilon if epsilon is not None else np.inf,
           "seed": seed, "sample_id": sample_id, "converged": converged, "error": err}
    if model is not None:
        p = model.predict_proba(reference_rows(cfg))[:, 1]
        row.update(dict(zip(cfg["counties"], p)))
    else:
        row.update({c: np.nan for c in cfg["counties"]})
    return row


def run_full(df, cfg, epsilons=None, runs=None, n_jobs=None):
    X, y = encode(df, cfg)
    epsilons = cfg["epsilons"] if epsilons is None else epsilons
    runs = cfg["runs_per_epsilon"] if runs is None else runs
    s = seeds(cfg["seed"], runs * len(epsilons))
    jobs = [delayed(_row)(X, y, cfg, None, cfg["seed"], -1, "nonprivate")]
    i = 0
    for eps in epsilons:
        for _ in range(runs):
            jobs.append(delayed(_row)(X, y, cfg, eps, s[i], -1, "dp"))
            i += 1
    rows = Parallel(n_jobs=n_jobs or cfg["n_jobs"])(jobs)
    return pd.DataFrame(rows)


def _boot_one(df, cfg, b, boot_seed, dp_seeds, epsilons):
    rng = np.random.default_rng(boot_seed)
    X, y = encode(resample_within_county(df, rng), cfg)
    out = [_row(X, y, cfg, None, boot_seed, b, "boot_nonprivate")]
    for eps, s in zip(epsilons, dp_seeds):
        out.append(_row(X, y, cfg, eps, s, b, "boot_dp"))
    return out


def run_bootstrap(df, cfg, epsilons=None, samples=None, n_jobs=None):
    epsilons = cfg["epsilons"] if epsilons is None else epsilons
    samples = cfg["bootstrap_samples"] if samples is None else samples
    s = seeds(cfg["seed"] + 1, samples * (1 + len(epsilons)))
    jobs = []
    for b in range(samples):
        block = s[b * (1 + len(epsilons)):(b + 1) * (1 + len(epsilons))]
        jobs.append(delayed(_boot_one)(df, cfg, b, block[0], block[1:], epsilons))
    nested = Parallel(n_jobs=n_jobs or cfg["n_jobs"])(jobs)
    return pd.DataFrame([r for rows in nested for r in rows])
