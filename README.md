# CS362: Does Combine tracking predict WR performance? (NFL Big Data Bowl 2027)

**Question:** Do the NFL Combine's sensor-tracking measurements (from the 40-yard dash and the route drills) predict how well a rookie wide receiver gets open in real games, beyond what height, weight and the official 40 time already tell us?

**Data:** the Kaggle NFL Big Data Bowl 2027 competition data: Combine results and tracking, plus 2023-2025 game tracking and play-by-play. The data is licensed CC BY-NC, and the competition rules forbid redistributing it, so **this repo has no raw data and no row-level tables.** It holds the code, the notebooks (with their saved outputs), the figures and the summary tables. Anyone who wants to rerun it has to download the data from Kaggle.

---

## Where it stands (short version)

Every planned test came back **null**: no detectable link. The rules for the main test and the separation test were committed to git before their results, and each test's power was simulated on fake data first. Some extension rules were written down but not committed beforehand; `PLAN.md` marks which.

The models themselves work. What failed is the hypothesis: in this sample, the Combine tracking does not show a link to in-game performance.

| Step | What it does | Result |
|---|---|---|
| 1. Measurement audit | Pulls features from the 40-yard-dash tracking traces and checks whether they repeat from rep to rep | 2 of 6 features are reliable (peak speed 0.94, 10-30 yd time 0.93). They share 70-80% of their variance with the official 40. |
| 2. Context model (ML) | Gradient boosting, cross-fit by player, predicts a receiver's separation from pre-snap context | **Works:** out-of-fold R² = 0.31 (ridge 0.27, baseline 0.00) |
| 3. Skill score | Empirical-Bayes shrinkage of each player's separation above expected | A real but small player trait (SD 0.11 yd), split-half reliability 0.58 |
| 4. Simulation | Power analysis on synthetic data before the real test | The test can only detect large effects (correlation about 0.66 or more with true skill) |
| 5. **Main test** | Size + 40 vs. size + 40 + tracking features, leave-one-draft-class-out | **Null:** ΔR² = -0.021, permutation p = 0.35 (n = 69 receivers) |
| Ext. R | Route-drill tracking features | No feature was reliable enough to test (all below 0.70) |
| Ext. C | Neural mixture-density "ghost receiver" model, then "cornering above expected" (CEOE) | The model is **calibrated** after temperature scaling. CEOE is barely reliable (0.70). Its link to separation is **null** (p = 0.29). The Combine-vs-game Bayesian model failed its fake-data check, so it was not fit on the real data. |
| 6. External checks | Descriptive comparisons with outside measures | Tracking speed agrees with the NGS athleticism score (rank correlation 0.53-0.67); the skill score shows no detectable link to career starts (-0.07) or snaps (-0.11) |

## Why it came out null

- **Small sample.** Only about 70 rookie WRs have both a full Combine record and enough game routes.
- **Overlap.** The tracking speed features mostly repeat what the official 40 already says.
- **Noise.** Separation is mostly context, quarterback and luck. The player skill signal is small and only moderately reliable.
- **Data limits.** Most Combine drills were run only once per player. Game tracking covers about one tracked player per play, so there are no defender positions.

A null here rules out only large effects. Smaller effects could still exist.

## The AI/ML parts that do work

- Gradient boosting vs. ridge regression with cross-fitting grouped by player and nested CV (Step 2)
- Empirical-Bayes shrinkage (Step 3)
- A neural network that outputs a 3-component Gaussian mixture, trained with a negative log-likelihood loss, with temperature scaling for calibration (Ext. C, Stage 1)
- Simulation-based power analysis, permutation tests and a hierarchical Bayesian model in PyMC (Steps 4-5, Ext. C)

## Repo layout

- `Final_Report_Group2.docx` and `Group2_Presentation.pptx`: the final report and the presentation deck.
- `PLAN.md`: the full lab notebook. It has every rule, every locked decision and every result, in the order they happened.
- `notebooks/`: one Jupyter notebook per step. All have their outputs saved.
- `src/`: the Python scripts that build and run each step.
- `out/`: the figures (`.png`) and summary tables (`.csv`). Row-level tables (one row per play or route) and cached tracking stay local and are git-ignored (licence).

## Running it

1. Install Python 3.14 and the packages in `requirements.txt`: `pip install -r requirements.txt` (plus `jupyter` to open the notebooks).
2. Download the competition data from Kaggle (NFL Big Data Bowl 2027) and extract the CSVs into `raw_data/nfl-big-data-bowl-2027/`.
3. Each `src/build_*_notebook.py` script builds the notebook for its step. Run the notebooks in order: step0 to step5, then stepR1, then stepC0 to stepC4.

The git history is the timestamp record for the committed rules, and `PLAN.md` explains each step.

Extra scripts: `src/step6_external_checks.py` (external checks), `src/fig_ghost_examples.py` (demo figure, needs the local Ext. C cache) and `src/build_final_report.py` (final report).
