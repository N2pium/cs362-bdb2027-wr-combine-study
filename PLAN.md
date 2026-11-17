# Does Combine sensor tracking predict WR performance beyond the 40 and size?

Position group: WR. Question: do reliable tracking-derived Combine metrics improve prediction of an
in-game WR skill score beyond (height, weight, official 40)? "No improvement" is an acceptable result.

Status key: [ ] todo  [x] done. Everything below the line "LOCKED BEFORE STEP 5" must be committed
before any Stage 3 (Combine -> skill) result is computed.

## Layout
- raw_data/nfl-big-data-bowl-2027/   extracted CSVs (CC BY-NC; never commit, never share outside the competition)
- src/                               one script per step, each prints what it did
- out/                               small derived tables and figures (no raw data)
- PLAN.md                            this file

## Notebooks (one per milestone; run top to bottom)
- [x] notebooks/step1_measurement_audit.ipynb (built by src/build_step1_notebook.py; covers 1a-1d). Tested by
      executing its code cells in order with plain Python; NOT yet opened in Jupyter/Colab (Jupyter not installed).
      Needs: pip install jupyter (or upload to Colab and download the Kaggle data there).

## Step 0 - Data audit  (learn: joins, missingness, leakage)  DONE: notebooks/step0_data_audit.ipynb
- [x] Joins clean: 0 duplicate keys, 0 orphans, draft_year agrees across tables.
- [x] WR cohort = combine_position == WR (107; 106 have player_play rows).
- [x] separation_at_pass_forward is missing on exactly the sacks (S) and scrambles (R), never otherwise (no forward
      pass). Not random: coverage sacks = nobody open. Outcome = "separation on routes where the QB threw the ball".
- [x] SAMPLE RULES (from audit, no model results used): season_type == REG only; lined_up_position in {WR, SLOT_WR};
      separation present. Missing context (cushion 5%, coverage 3.5%, motion 3%) kept via missing category/flag.
      Saved out/wr_routes.csv: 29,804 routes, 83 players.
- [x] Sample: 73 players have complete record (forty, height, weight, peak_speed, t10to30); 69 with >=20 routes
      (2023: 26, 2024: 24, 2025: 19). 24 Combine WRs (14 of 2025) have no REG routes -> survivorship, state in writeup.
- [x] PLAN CHANGE (made before any Stage 3 result): a single 2025 holdout of ~19 players is too small to judge
      models. Replace with LEAVE-ONE-DRAFT-CLASS-OUT (3 folds), report each class separately. Minimum-routes rule
      to be set in Step 3 from score reliability, not from Stage 3 results.
- [ ] Note: game tracking has ~1 tracked player per play -> no defender positions. Context must come from
      player_play columns.

- [x] MISSING-OUTCOME HANDLING (chosen by user): do not repair; REPORT each receiver's drop rate (sacks+scrambles per
      pass play), out/wr_drop_rate.csv, notebook 0 section 0g. Overall 12.5%; players >=100 plays: 3.6%-23.2%, median
      12.3%; more spread than chance (chi2 269 on 62 df) but mixes QB/line effects. Spearman with forty -0.15,
      peak_speed +0.17, t10to30 -0.20, weight -0.25 (n=57, none p<.05). Limitation stays in the writeup.
      Considered but NOT adopted: team-season term and worst-case fill as Step 5 sensitivities. Revisit if time allows.

## Step 1 - Measurement audit  (learn: reliability, ICC, Spearman-Brown, SEM, Deming regression)
- [x] 1a. Per-attempt features from the 40-yard-dash traces: time to 10 yd, time to 40 yd, peak speed,
      max acceleration. Two start rules, compared, not cherry-picked. (src/step1a_forty_features.py)
      Added a third, start-free metric t10to30 after start-dependent ones failed. Variants tried: A, B, t10to30.
- [x] 1b. (src/step1b_reliability.py, out/reliability_table.csv) WR-only Spearman-Brown: peak_speed 0.94,
      t10to30 0.93 PASS; t10_A 0.34, t10_B 0.38, t40_A 0.39, t40_B 0.46, max_accel 0.04 FAIL. Pooled-position
      numbers are inflated by range restriction; always report WR-only. n=82 WRs with 2 reps.
- [ ] (original 1b text) Rep-to-rep reliability (Pearson, Spearman, ICC(2,1), Spearman-Brown for mean of 2, SEM, Bland-Altman).
- [ ] 1c. Reliability of official 40 cannot be computed (one value); use tracking reps only.
- [x] 1d. (src/step1d_calibration.py, out/calibration_table.csv) Tuned on 2023-24, checked on 2025 (all positions).
      Best: start rule B, mean of reps -> official forty ~ -0.107 + 0.985*t40_B. 2025: bias -0.034 s, residual SD
      0.080 s, 95% limits of agreement -0.19..+0.12 s, r=0.966 (n=129). Residual SD ~ rep-to-rep SEM (0.082 s), so
      tracking vs official agrees about as well as two tracking reps agree with each other.
      Tracking 10-yd split vs official ten_yd_split is poor (r 0.41 rule A, 0.70 rule B): do not use.
      CAVEAT: t40 exists only for ~72-80% of attempts (traces ending short of 40 yd); missingness not checked for bias.
      OVERLAP (WR, n=94): r(t10to30, forty)=0.90, r(peak_speed, forty)=-0.83, r(peak, t10to30)=-0.83.
      => tracking features share ~70-80% of variance with the official 40. Expect small delta R^2.
      DECISION for Step 5 M1: add peak_speed and t10to30 (both passed the 0.70 gate); no other features.
- [ ] Gate: metric reliability (Spearman-Brown) >= 0.70 to enter any model.

## Step 2 - Stage 1 context model  (learn: ridge, leakage, cross-fitting)
- [ ] Target: separation_at_pass_forward per WR route (pass plays only).
- [ ] Features: pre-snap context only (route_ran, cushion, lined_up_position, coverage man/zone/type, down,
      yards_to_go, receiver_alignment, offense_formation, in_motion_at_ball_snap, play_direction, yards_to_end_zone,
      score diff, win prob). Never target / yards / EPA / dropback_duration.
- [x] FIX (before any Stage 3 result): yardline_number cannot tell own 45 from opponent 45. Replaced with
      yards_to_end_zone from yardline_side and possession_team (side blank only at the 50). Reran Steps 0, 2, 3.
      Boosting .307 -> .310, ridge .270 -> .269, k 304 -> 326; skill scores old vs new r = .998. Numbers below are post-fix.
- [x] DONE: notebooks/step2_context_model.ipynb. 5-fold cross-fit grouped by player, alpha tuned in a nested
      inner grouped CV (ridge alpha=10 every fold). Out-of-fold R^2: global mean -0.001, route-only 0.111,
      ridge 0.269, gradient boosting 0.310. Pre-registered rule (boost wins only if > ridge + 0.01) => BOOSTING USED
      (gap 0.041). Boosting hyperparameters fixed (depth 4, lr 0.05, 300 iters), not tuned.
      Robustness: grouped by game instead of player gives 0.311 (boosting) / 0.270 (ridge) -> no game-level inflation.
      Ablation (ridge): route 0.081, cushion 0.037, coverage type 0.019 matter; man/zone, formation, alignment, score
      ~0. Context explains ~31% of variance; the other ~69% = skill + QB + defender + luck.
      Residual mean -0.003, SD 1.741 (outcome SD 2.096). Short routes slightly under-predicted (screen +0.08 yd).
      Saved out/wr_routes_resid.csv. No team/QB term in this model (see missing-outcome note in Step 0).
- [x] Residual = actual - expected (out-of-fold).

## Step 3 - Stage 2 skill score  (learn: shrinkage / empirical Bayes)
RULES FIXED BEFORE RUNNING STEP 3 (no Combine feature is used anywhere in this step):
- PRIMARY variance estimate: random split of each player's GAMES into two halves, repeated 500 times. t2 = weighted
  covariance of the half means (only persistent effects can make halves agree). s2 = per-route noise from the half
  differences. This replaces REML/method of moments because routes in one game are not independent. The naive
  play-level ANOVA is reported only for comparison.
- k = s2/t2. skill_i = n_i/(n_i+k) * mean_resid_i. Bootstrap players for intervals on t2 and k.
- Minimum routes: smallest n with expected reliability n/(n+k) >= 0.50 (signal at least equal to noise).
- STOP RULE: if the 95% interval for t2 includes 0, separation residuals are not shown to be a stable player trait.
  Report that plainly; Step 5 may still run, but a null there would then say nothing about the Combine.
- Reported as cautions: year-to-year stability, teammate correlation (QB/team contamination), and whether players with
  fewer routes have lower residuals (shrinking them toward average would flatter them).
- [x] DONE: notebooks/step3_skill_score.ipynb, out/wr_skill_scores.csv (83 players).
      t2 = 0.0124 (true skill SD 0.111 yd; 95% interval 0.066-0.144), s2 = 4.05, k = 326 (95% interval 190-970).
      Naive ANOVA: t2 0.0154, s2 3.02, k 196 (understates noise; not used). Stop rule NOT triggered.
- [x] Reliability: split-half r 0.412, Spearman-Brown 0.583 (32 players with >=327 routes). Ceiling on correlation
      with peak_speed or t10to30 ~0.74. Year to year r 0.48, Spearman 0.38 (55 pairs, 39 players, not independent).
      Teammates r 0.05 (66 pairs, rookies only, weak test). Routes vs residual rho -0.10. Drop rate vs skill rho +0.14,
      p 0.45, n 32: no support for the Step 0 flattening idea.
- [ ] OPEN: minimum routes. Rule gives n >= 327: 29 complete players (2023: 15, 2024: 12, 2025: 2), so
      leave-one-class-out is barely meaningful. Alternative: n >= 20 (69 complete) with precision weights. DECIDE IN STEP 4 FROM
      SYNTHETIC DATA ONLY, then log the change here. The 0.50 rule stays as written unless that decision is logged.

## Step 4 - Simulation first  (learn: power, coverage, false-positive rate)
- [x] DONE: notebooks/step4_simulation.ipynb. Real Combine X, route counts, classes; simulated skill and residuals only.
- [x] Worlds run: effect 0; effect only through the 40; real extra effect (grid of f).
- [x] False positives (D + block): 4.6% world 1, 5.9% world 2. Mean delta R^2 about -0.07 in both (fit penalty, not 0).
- [x] DECISION by the rule below: OPTION D + BLOCK. Option A failed (7.7% false positives in world 2). D beat B by 0.035 at
      f = 0.20, just past the tie margin; a run before the noise and interval fixes put them level, so they are effectively equal.
- [x] Minimum detectable f = 0.43 (0.43-0.46 across runs) at n = 69, i.e. correlation ~0.66 with true skill, delta R^2 ~0.18.
      Power ~21% at f = 0.10. At the low end of t2, power stays under 80% even at f = 0.70. A null rules out only large effects.
- [x] Full chain (30 reruns of Stage 1): slope 1.03 +/- 0.02 vs perfect Stage 1 1.01. Stage 1 does not absorb planted skill.
- [ ] FAILED, NOT FIXED: CI coverage target ~95%. Fixed-error bootstrap 75-90%; refit bootstrap ~100%; jackknife ~99.5%
      (SE ~1.4x true spread). Stopped at three methods to avoid shopping. Jackknife kept as conservative; permutation test decides.
- [x] Bugs fixed here, on synthetic data only: (1) simulated noise too low (s2 3.72 vs 4.05: game size factor should be the
      equal-player average, c = 17.71, and naive s2 already includes game noise); now 3.96, still 2% low. (2) tie test failed on
      a gap of exactly 0.03 through floating-point rounding. Normal noise is assumed.
RULES FIXED BEFORE RUNNING STEP 4 (real Combine-vs-skill link stays unseen; only real X values, route counts, classes are used):
- Stage 3 model is ordinary (or weighted) least squares, because the plan never named one and it has no tuning.
- Options compared: A n>=327, shrunken skill, unweighted (plan as written). B n>=20, shrunken skill, unweighted.
  C n>=20, shrunken skill, weights n/(n+k). D n>=20, raw mean residual, weights 1/(t2 + s2/n).
- Permutation schemes compared: "block" (shuffle tracking columns, as planned) and "residualized" (shuffle only the part of
  tracking not explained by M0). Block breaks the .83-.90 correlation with the 40, so it may give a wrong null.
- CHOICE RULE: keep option+scheme pairs with false-positive rate <= 0.064 (5% + 2 SE at 1000 runs) in BOTH world 1 and
  world 2. Among those, take the highest power at f = 0.20. Differences within 0.03 count as ties; ties go to the
  option closest to the plan (A, then B, C, D), and block over residualized. If no pair qualifies, fix the pipeline.
- f = share of true skill variance from tracking beyond M0. Minimum detectable effect = smallest f with 80% power.
- CI coverage target = 95% around the mean delta R^2 in that scenario (the estimand is out-of-fold skill at this n).
- Full-chain check (Stage 1 refit on planted data): slope of estimated player mean residual on planted skill must be
  near 1; well below 1 means Stage 1 is absorbing skill through context proxies.

---- LOCKED BEFORE STEP 5: commit this file (git timestamp) before running anything below ----

## Step 5 - Stage 3 link  (learn: nested models, grouped CV, permutation tests, bootstrap)
- Baseline M0: height, weight, official forty.
- M1: M0 + peak_speed + t10to30 (the two that passed the Step 1 gate; chosen before seeing skill). No other features.
- Scaling: z-scores computed inside each training fold (no effect on least squares predictions; keeps folds clean).
- Sample and target (from Step 4): complete Combine record and >=20 routes (n = 69). Target = raw mean residual, weighted
  least squares with weights 1/(t2 + s2/n), t2 and s2 from Step 3. Report each player's shrunken skill for description only.
- Primary test (only one): M0 vs M1 pooled out-of-fold weighted R^2 from LEAVE-ONE-DRAFT-CLASS-OUT (3 folds; each class
  reported separately). Replaces the single 2025 holdout, which has too few players (see Step 0).
- Secondary: repeated 5-fold CV by player (5x10), same weighted least squares, delta R^2 averaged over repeats, seed 362.
- Stage 1 residuals are reused, not refit per class: Stage 1 sees no Combine data, and each play's expected value
  already comes from a model that excluded that player.
- Permutation test: shuffle the added feature block across players, 9999 times, seed 362. One-sided, p < 0.05. THIS DECIDES.
- t2 = 0.0124 and s2 = 4.051 are fixed from Step 3. n and sample rule are not changed after seeing results.
- READING THE RESULT, FIXED NOW: p < 0.05 and delta R^2 > 0 => tracking adds detectable value beyond size and the 40.
  Anything else => no detectable improvement; effects below f ~0.43 are not ruled out. Sensitivities cannot overturn this.
- Interval: delete-one-player jackknife with full refit, delta +/- 1.96 SE. Conservative in simulation; labeled as such.
- A slightly negative delta R^2 is the expected no-effect result. Report the detectable size (f ~0.43) beside any null.
- Sensitivity (labeled exploratory, same test each): unweighted; shrunken skill as target; add draft_overall_pick to both
  models (undrafted = last pick + 1); add player mean dropback_duration to both; Stage 1 refit WITHOUT cushion (defenders
  set cushion partly from the receiver's speed, so controlling for it may hide a speed effect). 2025-class results are
  reported but one season only.

RESULT (run after commit e2f4e41; notebooks/step5_stage3_test.ipynb): NO DETECTABLE IMPROVEMENT. delta R^2 -0.021, p 0.349,
jackknife 95% -0.17 to +0.13, n 69. Out-of-fold weighted R^2: M0 0.161, M1 0.140. By class: 2023 -0.006, 2024 -0.072, 2025 +0.011.
Repeated 5-fold mean -0.063. Sensitivities -0.022 to +0.004, none p < .05; without cushion -0.019, p .32.
Deviation from plan: dropback_duration exists only on offensive-line rows, so that sensitivity covers 65% of routes and 65 players
(first two attempts were buggy; primary unaffected). Unplanned observation, not a finding: in the descriptive fit weight has
the largest coefficient (-0.07) and the official 40 is ~0.

## Extension R - Route-drill tracking  (follow-up study; Step 5's result stands as reported)
Why: Step 5 only used 40-yard-dash tracking. The Combine also tracked WRs running routes. Stages 1-2 are unchanged.
Finding before any feature: nearly every route was run once (1-14 of ~100 WRs repeat any route), so rep-to-rep reliability
is impossible. Reliability here means agreement ACROSS routes.
RULES FIXED BEFORE COMPUTING ANY ROUTE FEATURE (R1 uses no skill data):
- Routes used (have a break): SLANT, CURL, DAGGER, COMEBACK, POST_CORNER L/R, SLOT_SAIL, SLOT_STRIKE, SPEED_OUT (both names).
  Not used: GO, RED_ZONE_FADE, OVER_SHOULDER, CIRCUS, GAUNTLET.
- Break = frame of largest turn rate (angle between the path over the previous 0.3 s and next 0.3 s, from x,y) among frames
  with s >= 1.5 yd/s, at least 1.0 s after trace start and 0.5 s before its end. No such frame = route dropped.
  CHANGED after looking at detector plots, before any reliability result: the first version (dir column, s >= 3, 0.5 s from
  start) landed on the release or missed the cut.
- Per-route features: route_peak_speed (max s); peak_turn (turn rate at the break); max_decel (largest speed drop rate from
  -0.8 to +0.2 s around the break); speed_retained (lowest s from -0.3 to +0.5 s / highest s from -1.0 to -0.2 s);
  reaccel (largest speed gain rate within 1.0 s after that lowest point). Rates use +/-0.2 s differences.
- Each feature is z-scored within drill and draft year (drills and venues differ), then averaged per player.
  CHANGED after detector plots and medians, before any reliability result: only COMEBACK, CURL, SLOT_STRIKE have a real hard
  cut (speed falls to 20-40% of entry; others keep 84-99%). Break features use those 3 routes, minimum 2. route_peak_speed
  uses all 10, minimum 4. Break features on all 10 are shown for comparison and are not eligible for the gate.
- Reliability: randomly split each player's routes in two, correlate half means across WRs, Spearman-Brown, 500 splits.
  Player bootstrap for a 95% interval. Reported, not gating: same-route repeats where they exist.
- GATE: Spearman-Brown >= 0.70, same as Step 1. Selection: at most 2 features go forward. If more than 2 pass, keep the 2
  with the smallest absolute correlation with the official forty. If none pass, the extension stops and that is the result.
- Stage 3 comes only after a new plan commit. Detector plots may be used to fix detection; reliability results may not.

R1 RESULT (notebooks/stepR1_route_drill_audit.ipynb): NO FEATURE PASSED; EXTENSION STOPS BY THE RULE ABOVE. Nothing goes to Stage 3.
Spearman-Brown, hard-cut routes (n 103): peak_turn .28, max_decel .09, speed_retained -.04, reaccel .19. route_peak_speed all 10
routes (n 106): .50 (95% .34-.62). Break features on all 10, comparison only: .12-.45. r(route_peak_speed, forty) = -.10.
Repeat pairs: 20 hard-cut (too few), 81 all routes; route_peak_speed r .55. These rules were logged in this file but not
committed before R1 ran, so they carry no git timestamp. Gauntlet (93 WRs repeated) was excluded by the rules and not examined.

## Step 6 - External checks
- [ ] Tracking 40 vs official 40 on 2025 (done in 1d).
- [ ] Synthetic planted-effect results (Step 4).
- [ ] ngs_athleticism_score vs tracking features and M0.
- [ ] Skill score vs career_games_started / snaps / Pro Bowl (not used in fitting).
- [ ] Public NFL leaderboards (UNVERIFIED - need user to paste or approve a fetch).

## Step 7 - Writeup
- Report reliability table, calibration plot, skill-score reliability, M0 vs M1 with CI and permutation p,
  simulation results, and a plain statement of what n ~ 90 can and cannot show.
