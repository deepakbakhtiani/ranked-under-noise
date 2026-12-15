# Ranked Under Noise

Demo and reproducible pipeline for *Ranked Under Noise: How Differential Privacy Shapes Which
Counties Get Reviewed in Public Health Planning* (CY7790, Northeastern).

**Question.** Does differential privacy change which Massachusetts counties a public health analyst
would shortlist for closer review, when counties are ranked by a model's estimated probability of
emergency department (ED) use?

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
streamlit run app.py          # interactive demo (toy data by default)
./run_all.sh                  # full 200-run experiment, writes outputs/
```

## Using Synthea data
1. Generate Massachusetts patients with CSV export on, e.g.
   `./run_synthea -p 100000 Massachusetts --exporter.csv.export=true`
2. Copy `patients.csv` and `encounters.csv` into `data/synthea/csv/`.
3. Set `data.source: synthea` in `config.yaml` and check `window_start` falls inside the simulated history.
4. Read the cohort audit printed by `run_all.sh` (dropped rows, people with no records) before
   trusting any result.

## What the demo shows, and the claim each panel tests
| Panel | Claim tested |
|---|---|
| Which counties make the list | Privacy noise can change who is shortlisted |
| How the list holds up as the budget changes | Lists drift more at smaller epsilon (descriptive, not a recommended budget) |
| The cutoff contest | Swaps concentrate where the k-th and (k+1)-th scores are close |
| Smaller counties move more | Scores built from fewer people vary more under DP |
| Privacy noise vs sampling noise | Some changes come from ordinary sampling variation, not privacy |
| Review worksheet | Practical output: flags near-ties instead of implying a clear winner |
| What the guarantee covers | One row per person, fixed bounds, norm check, and the limits of the claim |

"Claim tested" means the panel measures it. Whether it holds is what the results tell you.

## What the privacy guarantee does and does not cover
- Each DP fit is ε-DP for the model coefficients, given fixed bounds and `data_norm = √3`.
- One row per person, so record-level protection equals person-level protection.
- Running many fits on the same data is an evaluation of variability, not a release.
- A real-data release would need cumulative accounting and protection for any counts shown.
- Synthetic results say nothing yet about real Massachusetts patients.

## Layout
```
config.yaml            every setting
rankednoise/data.py    Synthea cohort builder, toy generator, within-county bootstrap
rankednoise/features.py fixed-bound encoding, reference patient rows
rankednoise/models.py  sklearn and diffprivlib logistic regression, failure logging
rankednoise/experiments.py repeated DP fits, bootstrap
rankednoise/metrics.py overlap, selection frequency, cutoff gap, moves, Brier
rankednoise/summarize.py tables and the review worksheet
app.py                 Streamlit demo
tests/                 uniqueness and norm checks
.cursor/rules/         scope and privacy rules for Cursor's AI
```

> All patient data is synthetic (Synthea). No real patients are included. The raw Synthea files are too large for GitHub, so only the saved results in `outputs/` are here.
