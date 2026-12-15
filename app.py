"""Ranked Under Noise: interactive demo.
Run: streamlit run app.py
"""
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from rankednoise import metrics as M
from rankednoise import saved as S
from rankednoise.config import load_config
from rankednoise.data import load_cohort
from rankednoise.experiments import run_bootstrap, run_full
from rankednoise.features import DATA_NORM, encode, reference_rows
from rankednoise.summarize import nonprivate_scores, summary_by_epsilon, worksheet

INSIDE, OUTSIDE, ACCENT = "#1F5C73", "#B8C4C8", "#B5452E"

st.set_page_config(page_title="Ranked Under Noise", layout="wide")
cfg = load_config()
C = cfg["counties"]


@st.cache_data(show_spinner=False)
def cohort():
    return load_cohort(cfg)


@st.cache_data(show_spinner="Fitting models across the privacy budgets...")
def full_fits(runs):
    df, _ = cohort()
    return run_full(df, cfg, runs=runs)


@st.cache_data(show_spinner="Resampling patients within counties...")
def boot_fits(samples, eps):
    df, _ = cohort()
    return run_bootstrap(df, cfg, epsilons=[eps], samples=samples)


_raw = Path(cfg["data"]["synthea_dir"])
HAVE_RAW = (_raw / "patients.csv").exists() and (_raw / "encounters.csv").exists()

# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    saved = Path(cfg["output_dir"]) / "fits_full.csv"
    modes = ["View paper results"] + (["Run a new experiment"] if HAVE_RAW else [])
    mode = st.radio("Mode", modes)
    if not HAVE_RAW:
        st.caption("Live runs need the raw Synthea files, which are too large for GitHub. See the README.")
    use_saved = saved.exists() and mode == "View paper results"
    if use_saved:
        runs = 200
        st.caption("Saved study: 200 fits per privacy setting and 200 resamples.")
    else:
        runs = st.slider("DP fits per privacy budget", 20, 200, 50, 10,
                         help="The paper uses 200. Fewer runs make the demo faster.")
    eps = st.select_slider("Privacy budget (epsilon)", options=cfg["epsilons"], value=1,
                           format_func=lambda e: "ln 2" if abs(e - np.log(2)) < 1e-9 else f"{e:g}")
    k = st.radio("Shortlist size", [1, 3, 5], index=1, horizontal=True)
    do_boot = True if use_saved else st.checkbox("Compare with sampling noise (slower)")
    boot_n = 200 if use_saved else st.slider("Resamples", 10, 200, 30, 10, disabled=not do_boot)

if use_saved:
    df, audit = None, None
    sizes = S.county_sizes(cfg)
elif HAVE_RAW:
    df, audit = cohort()
    sizes = df["county"].value_counts()
else:
    st.error("No saved results and no patient files found. See the README.")
    st.stop()
fits = pd.read_csv(saved) if use_saved else full_fits(runs)
np_s = nonprivate_scores(fits, C)
order = M.ranking(np_s)
ref_top = M.top_k(np_s, k)
dp = fits[(fits["kind"] == "dp") & np.isclose(fits["epsilon"], eps)].dropna(subset=C)

# ---------- header ----------
st.title("Ranked Under Noise")
st.write("Does differential privacy change which Massachusetts counties a public health analyst "
         "would shortlist for closer review, when counties are ranked by a model's estimated "
         "probability of emergency department use?")
if use_saved:
    st.info("Showing the paper's saved results (200 runs per setting). Nothing on this page is recomputed.")
else:
    st.warning("New experiment: these are fresh runs and will differ by a few points from the paper.")
if cfg["data"]["source"] != "synthea":
    st.warning("Running on made-up toy data. Switch `data.source` to `synthea` in config.yaml "
               "before reading anything into these numbers.")

failed = int(fits[(fits["kind"] == "dp") & np.isclose(fits["epsilon"], eps)][C[0]].isna().sum())
c1, c2, c3, c4 = st.columns(4)
ov = M.overlap_with(dp, C, ref_top, k)
gap, kin, kout = M.cutoff_gap(dp, np_s, k)
c1.metric("People in cohort", f"{S.cohort_total(cfg) if use_saved else len(df):,}")
c2.metric(f"Fits with the same top {k}", f"{(ov == k).mean():.0%}")
c3.metric("Average overlap", f"{ov.mean():.2f} of {k}")
c4.metric("Failed fits (kept in logs)", failed)

# ---------- 1. who makes the list ----------
st.subheader("Which counties make the list")
st.caption("Claim tested: privacy noise can change which counties are shortlisted, "
           "even when the nonprivate ranking is fixed.")
freq = M.selection_frequency(dp, C, k).reindex(order)
bar = pd.DataFrame({"county": order, "frequency": freq.values,
                    "nonprivate": ["In nonprivate top " + str(k) if c in ref_top else "Outside" for c in order]})
st.altair_chart(alt.Chart(bar).mark_bar().encode(
    x=alt.X("county:N", sort=order, title="County (nonprivate rank order)"),
    y=alt.Y("frequency:Q", title=f"Share of DP fits placing county in top {k}", axis=alt.Axis(format="%")),
    color=alt.Color("nonprivate:N", scale=alt.Scale(range=[INSIDE, OUTSIDE]), legend=alt.Legend(title=None)),
    tooltip=["county", alt.Tooltip("frequency:Q", format=".0%")]
).properties(height=300), use_container_width=True)

# ---------- 2. stability across budgets ----------
st.subheader("How the list holds up as the budget changes")
st.caption("Claim tested: lists drift further from the nonprivate result at smaller epsilon. "
           "These are descriptive results, not a recommended budget.")
summ = summary_by_epsilon(fits, cfg, k)
st.altair_chart(alt.Chart(summ).mark_line(point=True, color=INSIDE).encode(
    x=alt.X("epsilon:Q", scale=alt.Scale(type="log"), title="Epsilon (log scale)"),
    y=alt.Y("share_identical_list:Q", title=f"Share of fits with identical top {k}",
            axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
    tooltip=[alt.Tooltip("epsilon:Q", format=".3g"), alt.Tooltip("mean_overlap:Q", format=".2f"),
             alt.Tooltip("share_identical_list:Q", format=".0%")]
).properties(height=260), use_container_width=True)

# ---------- 3. cutoff ----------
if k < len(order):
    st.subheader("The cutoff contest")
    st.caption(f"Claim tested: swaps concentrate where scores are close. Gap = {kin} (nonprivate #{k}) "
               f"minus {kout} (nonprivate #{k+1}), in percentage points. Below zero, they swapped.")
    nonpriv_gap = (np_s[kin] - np_s[kout]) * 100
    g = pd.DataFrame({"gap": gap.values})
    hist = alt.Chart(g).mark_bar(color=INSIDE).encode(
        x=alt.X("gap:Q", bin=alt.Bin(maxbins=40), title="Signed score gap (pp)"), y=alt.Y("count()", title="DP fits"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=ACCENT, strokeWidth=2).encode(x="x:Q")
    st.altair_chart((hist + rule).properties(height=240), use_container_width=True)
    st.write(f"Nonprivate gap: **{nonpriv_gap:.2f} pp**. Share of DP fits where the two swapped: "
             f"**{(gap < 0).mean():.0%}**.")

# ---------- 4. small counties ----------
st.subheader("Smaller counties move more")
st.caption("Claim tested: county scores built from fewer people vary more under privacy noise.")
spread = pd.DataFrame({"county": C, "people": [int(sizes.get(c, 0)) for c in C],
                       "spread": [(dp[c].quantile(.95) - dp[c].quantile(.05)) * 100 for c in C]})
pts = alt.Chart(spread).mark_circle(size=90, color=INSIDE).encode(
    x=alt.X("people:Q", scale=alt.Scale(type="log"), title="People in county (log scale)"),
    y=alt.Y("spread:Q", title="DP score spread, 5th to 95th percentile (pp)"),
    tooltip=["county", "people", alt.Tooltip("spread:Q", format=".1f")])
labels = pts.mark_text(align="left", dx=7, fontSize=11, color="#1C2629").encode(text="county")
st.altair_chart((pts + labels).properties(height=300), use_container_width=True)

# ---------- 5. privacy vs sampling ----------
st.subheader("Privacy noise compared with sampling noise")
st.caption("Claim tested: some list changes come from ordinary sampling variation, not privacy. "
           "Patients are resampled within counties, then refit with and without DP.")
if do_boot:
    if use_saved:
        b = S.load_bootstrap(cfg)
        b = b[(b["kind"] == "boot_nonprivate") | np.isclose(b["epsilon"], eps)].dropna(subset=C)
    else:
        b = boot_fits(boot_n, eps).dropna(subset=C)
    parts = [("Resampled, nonprivate", b[b["kind"] == "boot_nonprivate"]),
             ("Resampled, DP", b[b["kind"] == "boot_dp"]),
             ("Full data, DP", dp)]
    comp = pd.concat([pd.DataFrame({"source": name, "overlap": M.overlap_with(d, C, ref_top, k).values})
                      for name, d in parts])
    tbl = comp.groupby("source")["overlap"].agg(mean_overlap="mean",
                                                identical=lambda s: (s == k).mean()).reindex([p[0] for p in parts])
    st.dataframe(tbl.style.format({"mean_overlap": "{:.2f}", "identical": "{:.0%}"}), use_container_width=True)
else:
    st.info("Turn on “Compare with sampling noise” in the sidebar to run this check.")

# ---------- 6. worksheet ----------
st.subheader("Review worksheet")
st.caption("The practical output: a comparison table that flags near-ties rather than "
           "implying one county clearly deserves priority.")
ws = worksheet(fits, cfg, eps, sizes, k)
st.dataframe(ws.style.format({"nonprivate_score_pct": "{:.1f}", "dp_median_score_pct": "{:.1f}",
                              "dp_score_spread_pp": "{:.1f}", "dp_shortlist_frequency": "{:.0%}"}),
             use_container_width=True, hide_index=True)
st.download_button("Download worksheet (CSV)", ws.to_csv(index=False), f"worksheet_eps_{eps:g}_top{k}.csv")

# ---------- 7. guarantee scope ----------
st.subheader("What the privacy guarantee covers here")
if use_saved:
    st.write("The library audit saved with the study is below, for anyone who wants to check how the privacy mechanism is applied.")
    with st.expander("Technical: how diffprivlib applies the privacy mechanism"):
        st.code((Path(cfg["output_dir"]) / "dp_check.txt").read_text())
else:
    X, _ = encode(df, cfg)
    checks = pd.DataFrame({
        "Check": ["Each person appears once (record-level = person-level protection)",
                  f"Every encoded row has norm ≤ √3 = {DATA_NORM:.3f}",
                  "Age bounds and data_norm set in config, not estimated from records",
                  "Reference patient rows also within the norm bound"],
        "Result": ["Pass" if df["person_id"].is_unique else "Fail",
                   "Pass" if np.linalg.norm(X, axis=1).max() <= DATA_NORM + 1e-12 else "Fail",
                   f"Age {cfg['features']['age_min']} to {cfg['features']['age_max']}",
                   "Pass" if np.linalg.norm(reference_rows(cfg), axis=1).max() <= DATA_NORM + 1e-12 else "Fail"]})
    st.table(checks)
st.markdown(
    "- Each DP fit is ε-DP for the model's coefficients. This demo runs many fits on the same data "
    "to **measure variability**. It is not a release: publishing all of them would spend the budget "
    "once per fit.\n"
    "- A real-data release would also need cumulative privacy accounting and protection for any "
    "county counts shown alongside the scores, including the counts in this worksheet.\n"
    "- A county score is the predicted probability for one reference patient "
    f"(age {cfg['reference_patient']['age']}, sex code {cfg['reference_patient']['sex']}). "
    "It is not the county's observed ED rate and does not mean the county causes ED use.\n"
    "- Results here come from synthetic records and say nothing yet about real Massachusetts patients.")
