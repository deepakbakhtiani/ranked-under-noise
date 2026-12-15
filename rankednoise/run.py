import argparse
import json
from pathlib import Path
import numpy as np
from .config import load_config
from .data import load_cohort
from .experiments import run_full, run_bootstrap
from .features import encode
from .metrics import brier_cv
from .summarize import summary_by_epsilon, worksheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--skip-bootstrap", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg["output_dir"]); out.mkdir(exist_ok=True)

    df, audit = load_cohort(cfg)
    print("Cohort audit:", json.dumps(audit, indent=2))
    (out / "audit.json").write_text(json.dumps(audit, indent=2))

    full = run_full(df, cfg)
    full.to_csv(out / "fits_full.csv", index=False)

    summaries = [summary_by_epsilon(full, cfg, k) for k in [cfg["shortlist_k"], *cfg["also_report_k"]]]
    import pandas as pd
    pd.concat(summaries).to_csv(out / "summary_by_epsilon.csv", index=False)

    X, y = encode(df, cfg)
    brier = [{"epsilon": "nonprivate", "brier_cv": brier_cv(X, y, cfg, None, cfg["seed"])}]
    brier += [{"epsilon": e, "brier_cv": brier_cv(X, y, cfg, e, cfg["seed"])} for e in cfg["epsilons"]]
    pd.DataFrame(brier).to_csv(out / "brier.csv", index=False)

    sizes = df["county"].value_counts()
    for e in cfg["epsilons"]:
        worksheet(full, cfg, e, sizes).to_csv(out / f"worksheet_eps_{e:g}.csv", index=False)

    if not args.skip_bootstrap:
        run_bootstrap(df, cfg).to_csv(out / "fits_bootstrap.csv", index=False)
    print("Wrote results to", out)


if __name__ == "__main__":
    main()
