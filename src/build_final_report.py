"""Builds Final_Report_Group2.docx from the results recorded in PLAN.md (run: python src/build_final_report.py)."""
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text):
    doc.add_paragraph(text)


def bullets(items):
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def table(rows):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]), style="Light Grid Accent 1")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            t.cell(i, j).text = str(value)


def figure(name, caption):
    doc.add_picture(str(OUT_DIR / name), width=Inches(6.2))
    doc.add_paragraph(caption, style="Caption")


doc.add_heading("Faster on Paper, Open on the Field? Testing Whether NFL Combine Tracking Predicts Rookie "
                "Receiver Separation", level=0)
p("CS 36210: Introduction to Artificial Intelligence. Final report. Group 2: Antonio Vaquera, Nikolas Vasilevskas.")

h("Summary")
p("We asked whether sensor tracking from the NFL Combine predicts how well a rookie wide receiver gets open in games, "
  "beyond height, weight and the official 40-yard dash. We found no detectable improvement (change in out-of-fold "
  "R² = −0.021, permutation p = 0.35, 69 receivers). A simulation run beforehand shows the test could reliably find "
  "only large effects, so smaller ones are not ruled out.")

h("Data")
p("NFL Big Data Bowl 2027 competition data (CC BY-NC): Combine results and tracking, and 2023-2025 game tracking and "
  "play information. Outcome: separation from the nearest defender when the pass is thrown, on regular-season routes by "
  "wide receivers (29,804 routes, 83 players). Separation does not exist on sacks and scrambles, so those plays are "
  "missing and the missingness is not random.")

h("Method and results")
h("1. Measurement reliability", 2)
p("Features were computed from each 40-yard-dash attempt and compared between a player's two attempts "
  "(Spearman-Brown reliability, cutoff 0.70). Peak speed (0.94) and the 10-to-30-yard time (0.93) passed; start-based "
  "times and maximum acceleration failed. The two passing features share about 70-80% of their variance with the "
  "official 40.")
figure("rep_vs_rep_wr.png", "Attempt 1 against attempt 2 for the two reliable features.")

h("2. Context model", 2)
p("A gradient boosting model predicts the separation expected from pre-snap context, cross-fit in folds grouped by "
  "player. Out-of-fold R²: global mean 0.00, route only 0.11, ridge 0.27, boosting 0.31. Boosting was used because it "
  "beat ridge by more than the 0.01 margin set beforehand.")
figure("context_model_diagnostics.png", "Calibration and residuals of the context model.")

h("3. Skill score", 2)
p("Each player's average actual-minus-expected separation was shrunk toward zero according to the number of routes "
  "(empirical Bayes). The true spread between players is about 0.11 yards; split-half reliability is 0.58.")

h("4. Power simulation", 2)
p("Before the real test, effects of known size were planted in synthetic outcomes. The test reaches 80% power only when "
  "tracking explains about 43% of true skill variance beyond the baseline (correlation about 0.66).")
figure("sim_power.png", "Power of the main test under four candidate designs. Design D was selected.")

h("5. Main test", 2)
p("Baseline: height, weight, official 40. Comparison: baseline plus peak speed and 10-to-30-yard time. Weighted least "
  "squares, leave-one-draft-class-out, 9,999 permutations. The rules were committed to git before the result.")
table([["Quantity", "Value"],
       ["Out-of-fold weighted R², baseline", "0.161"],
       ["Out-of-fold weighted R², with tracking", "0.140"],
       ["Change in R²", "−0.021 (conservative 95% interval −0.17 to +0.13)"],
       ["Permutation p, one-sided", "0.35"],
       ["Change by draft class 2023 / 2024 / 2025", "−0.006 / −0.072 / +0.011"]])
p("Sensitivity analyses (unweighted, shrunken target, adding draft pick, removing cushion from the context model) "
  "ranged from −0.022 to +0.004, none with p < 0.05.")
figure("stage3_permutation.png", "The real result against 9,999 shuffles of the tracking features.")

h("Extensions")
h("Route drills", 2)
p("No break feature from the Combine route drills reached the 0.70 reliability cutoff, so none was tested.")
h("Ghost receiver and cornering above expected (exploratory)", 2)
p("A mixture-density network (two layers of 32 units, three Gaussian components, negative log-likelihood loss) predicts "
  "where an average rookie receiver is 0.5 s and 1.0 s after a route break. It first failed its calibration check "
  "(its 50% region held about 44% of positions). Temperature scaling fixed this, and because the change came after a "
  "failed check, everything in this extension is exploratory.")
figure("ghost_examples.png", "Predicted regions and real positions for the most typical break of four routes.")
p("Of four cornering scores, one passed reliability, barely (0.703, interval 0.52-0.81). Its link to separation was not "
  "detected (slope 0.061 yards per unit, p = 0.29); that test could reliably find only correlations of about 0.6 or "
  "more. A Bayesian model linking Combine cornering to game cornering failed its fake-data check and was not fit to "
  "real data.")

h("External checks (descriptive)")
table([["Compared", "Players", "Spearman (95% interval)"],
       ["NGS athleticism score vs official 40", "97", "−0.72 (−0.79 to −0.60)"],
       ["NGS athleticism score vs 10-30 yd time", "94", "−0.67 (−0.76 to −0.54)"],
       ["NGS athleticism score vs peak speed", "94", "0.53 (0.36 to 0.66)"],
       ["Skill score vs career games started (within class)", "69", "−0.07 (−0.29 to 0.18)"],
       ["Skill score vs career offensive snaps (within class)", "69", "−0.11 (−0.33 to 0.14)"]])
p("The tracking speed features behave like other athleticism measures. The skill score shows no detectable relationship "
  "with career usage, so it should not be read as a measure of overall receiver quality. Only 2 of the 69 players have "
  "a Pro Bowl ballot flag, too few to analyse.")

h("Limitations")
bullets(["About 70 players: only large effects are detectable.",
         "The outcome is noisy; pre-snap context explains about 31% and the rest includes quarterback, defender and luck.",
         "Game tracking covers about one player per play, so defender positions are unavailable.",
         "24 Combine receivers had no regular-season routes, so the sample favours players who made it onto the field.",
         "Interval estimates for the main test did not reach their coverage target in simulation; the permutation test "
         "decides, and the interval is labelled conservative.",
         "The route-drill and early extension rules were written down but not committed to git before they ran."])

h("Conclusion")
p("In this sample, Combine tracking did not add detectable information about receiver separation beyond size and the 40. "
  "This is not evidence that tracking is useless: it says that any effect is probably not very large. More draft classes "
  "and defender tracking would allow a sharper answer.")

h("Reproducing the work")
p("The repository holds the code, notebooks and figures. PLAN.md records every rule and result in order. The competition "
  "licence does not allow redistributing the data, so it must be downloaded from Kaggle.")

doc.save(ROOT / "Final_Report_Group2.docx")
print("saved", ROOT / "Final_Report_Group2.docx")
