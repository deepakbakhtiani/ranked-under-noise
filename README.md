# Ranked Under Noise

Does differential privacy change which counties a public health team would look at first? A stability study on synthetic Massachusetts emergency department (ED) data.

Course project for CY7790 (Northeastern University), under Prof. Jayshree Sarathy. Author: Deepak Bakhtiani.

All patient data is synthetic (MITRE's Synthea). No real patients are included.

## The question

A health department ranks Massachusetts's 14 counties by a model's estimated chance of an ED visit and opens the reports for the top three. If that model is trained with differential privacy, does the same top three come back? Or was the list already unstable before any privacy noise?

## Try it in one minute

Clone the repo and run `streamlit run app.py`. It opens in **View paper results** mode, which reads the saved experiment in `outputs/` and needs no patient data. Choose epsilon = 2 and a shortlist of three counties.

Without privacy noise, resampling brought back the original three counties in 46 of 200 runs (23%). With privacy noise on those same samples, they returned in 24 of 200 (12%). The saved runs are in [`fits_bootstrap.csv`](https://github.com/deepakbakhtiani/ranked-under-noise/blob/b88b60962bbd108cf323beef13609b24afbf6038/outputs/fits_bootstrap.csv).

"Run a new experiment" retrains the models and needs the raw Synthea files. Its numbers will differ from the paper by a few points.

## Why this project

Earlier work on differential privacy and decisions, such as the Census studies on redistricting and school funding, adds noise to finished statistics. Here the noise enters earlier, while a model learns from patient records, and the decision under test is the shortlist. The goal is not to recommend an epsilon. It is to offer a check: how often does a ranking keep its place?

## What I did

- **Data.** 114,739 simulated Synthea records. I kept the 77,765 adults alive at the start of 2025 (dropped 13,676 deceased and 23,298 under 18). One row per person. Outcome: at least one ED visit in 2025.
- **Model.** Logistic regression on age, sex and 13 county flags. The private version is IBM diffprivlib 0.6.6 `LogisticRegression` (objective perturbation).
- **County score.** The predicted probability for one reference patient (a 50-year-old woman) placed in each county. Only the county changes. The top three scores form the shortlist.
- **Three comparisons, 200 repeats each.**
  - A. Privacy only: same patients, fresh noise each run.
  - B. Sampling only: no privacy, new random patients within each county.
  - C. Both: the private model on those same resamples.
- **Privacy settings.** Eight epsilons: 0.1, 0.25, 0.5, ln 2 (0.69), 1, 2, 5, 10.
- **Main measure.** Exact match: all three original counties return, in any order.

## Findings

**The last review slot is nearly tied.** Original ranking: Essex, Hampden, Berkshire, then Dukes. Berkshire (16.93%) leads Dukes (16.81%) by 0.12 percentage points.

**The list was already unstable.** With no privacy, resampling patients returned the same three counties in 46 of 200 runs (23%).

**Average error missed the change.** The Brier score was 0.1186 without privacy and at epsilon 2. Exact matches fell from 23% to 12% (resampling alone versus resampling plus privacy).

| Epsilon | Same top 3, privacy only | Same top 3, privacy + resampling |
|---|---|---|
| 0.1 | 0% | 0% |
| 0.25 | 1.5% | 1% |
| 0.5 | 2% | 0% |
| ln 2 | 0% | 2.5% |
| 1 | 1% | 0.5% |
| 2 | 15% | 12% |
| 5 | 39.5% | 20.5% |
| 10 | 55% | 23% |

**Small counties moved onto the list.** At epsilon about 0.69, share of private runs that placed each county in the top three: Dukes 46% (215 adults), Nantucket 42% (116), Essex 38% (8,453), Hampden 38% (5,077), Berkshire 36% (1,511). Smaller counties' scores also swung more across runs. This is an observation in this synthetic cohort. I did not test whether county size is the cause.

**Even without privacy, third place was a toss-up.** Dukes scored above Berkshire in 45.5% of the resamples.

## Takeaway

A ranking gives an order. This check shows how much weight to put on it. Before treating third place as a clear priority, check how often the county keeps that slot.

## Limits

- Synthetic patients. Results describe the method, not real Massachusetts residents.
- One simulation, one reference patient, one shortlist size in the main results.
- The study measures shortlist stability, not disclosure of any patient's record.
- Many private runs are used to measure variability. A real release would publish one model and need privacy accounting.
- No recommended epsilon.

## Reproduce

Use Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Generate Massachusetts data with Synthea (100,000 people, seed 20261204) and put the CSVs in `data/synthea/csv`. The raw files are too large for GitHub, so they are not included.
2. Run the full experiment: `./run_all.sh` (writes to `outputs/`).
3. Start the demo: `streamlit run app.py`.

Saved results from the 200-run experiment are in `outputs/`. In the app, "Use saved results" reads them. Live runs vary by a few points, which is normal sampling wobble, so use the `outputs/` files for reported numbers.

## Repo layout

- `rankednoise/`: data cohort, features, models, experiments, metrics, summaries
- `app.py`: Streamlit demo
- `config.yaml`: settings (epsilons, county list, reference patient)
- `outputs/`: saved results from the 200-run experiment
- `tests/`: cohort tests

## Related work

- Kenny et al. (2021). The use of differential privacy for census data and its impact on redistricting. Science Advances.
- Cohen, Duchin, Matthews, Suwal (2022). Private numbers in public policy: Census, differential privacy, and redistricting. Harvard Data Science Review.
- Pujol et al. (2020). Fair decision making using privacy-protected data. FAT*.
- Steed, Liu, Wu, Acquisti (2022). Policy impacts of statistical uncertainty and privacy. Science.
- Li et al. (2023). Impacts of census differential privacy for small-area disease mapping to monitor health inequities. Science Advances.
- Mizani et al. (2025). Differential privacy on UK Biobank health records. JAMIA, doi:10.1093/jamia/ocaf090.
- Walonoski et al. (2018). Synthea: an approach, method, and software mechanism for generating synthetic patients. JAMIA.

## Acknowledgments

Thanks to Prof. Jayshree Sarathy and the CY7790 class for the questions that shaped this project.
