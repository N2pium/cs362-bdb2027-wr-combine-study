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

## Extension C - "Ghost prospect" cornering baseline and CEOE  (new study; Step 5 and Extension R stand as reported)
Questions (any can come out null): (1) where is an average rookie WR expected to be 0.5 s and 1.0 s after a route break, given
size, 40, route and entry speed; (2) do some WRs beat that reliably in games (CEOE); (3) does game CEOE predict the separation
residual; (4) secondary: does Combine cornering reflect the same trait.
Order of access: Stage 0 and 1 use game tracking and pre-snap labels only. Separation is not opened before Stage 3, Combine
tracking not before Stage 4. Stage 3 and Stage 4 rules are written here and committed before either runs. A failed gate stops
the study at that stage. Detector settings may change from trajectory plots only; each change is logged below.

### Stage 0 - Feasibility  (notebooks/stepC0_break_feasibility.ipynb; logic in src/stepC_kinematics.py)
- Sample: Step 0 rules (REG, WR/SLOT_WR, Combine WR cohort, route_ran present) = 34,052 routes, 83 players; 33,997 have tracking.
  Tracking for these routes is cached in out/cache_stepC/ (raw rows, git-ignored). dt is 0.1 s on every frame.
- Kinematics per (game, play, player): Savitzky-Golay order 2, window 5 frames; velocity and acceleration from the same fit;
  heading = atan2(vx, vy); tangential and normal acceleration. Curvature not used. `dir` cross-check: median gap 0.76 degrees.
- Apex = frame of largest turn (path over previous 0.3 s vs next 0.3 s) among frames with smoothed speed >= 1.5 yd/s, from
  ball_snap to pass_forward, with [t0 - 1.0 s, t0 + 1.0 s] ending before the first of pass_arrived, pass_outcome_*,
  dropped_pass, pass_tipped, autoevent_passinterrupted.
- Canonical frame: apex to (0, 0); approach (t0 - 0.5 s -> t0) along +y; left turns mirrored so every break turns toward +x.
- DETECTOR CHANGES, made from trajectory plots only (no model, reliability or outcome number existed):
  1. Window must start at or after ball_snap (t0 - 1.0 s >= snap). Reason: 24% of first-run windows started before the snap;
     plots showed the apex on the release off the line, with a set stance as the "entry state".
  2. Apex must be a local peak of the turn, else the route is dropped. Reason: in 37% of first-run routes the largest allowed
     turn sat on the last allowed frame, on the way into a cut that came after the throw or under 1.0 s before the ball arrived.
  Smoothing window unchanged (5). First run: 29,426 apexes. After both changes: 17,272 (dropped: 11,695 apex on edge,
  4,223 no forward pass, 798 no allowed frame, 9 no snap).
- FIRST PROPOSAL, from counts only: turn at the apex 15-90 degrees (IN/OUT counts jump from ~250 in 10-15 to ~600 in 15-20;
  GO/POST/CROSS sit below 15; 1 route above 90). Minimum 20 breaks per player (>= ~10 per half; same minimum as Step 5).
  Result under it: 5,747 breaks, 61 players with >= 20.
- ANGLE WINDOW CHANGED AFTER USER REVIEW (from counts and plots; no model, reliability or outcome number existed):
  the turn at the apex compares 0.3 s before with 0.3 s after, so it measures sharpness, not the size of the cut (turn 15-20
  = median total direction change 66 degrees). A break must now pass BOTH: turn 15-90 AND total direction change 45-135
  degrees (direction over t0-1.0..-0.7 s vs t0+0.7..+1.0 s). Reason: 354 sharp wiggles returned to the original line (total
  < 45) and 182 reversed by more than 135. Total change alone was rejected: it admits 2,310 gradual bends with no real apex.
- NO INPUT DERIVED FROM THE MEASURED ANGLE (decided at the same review): no speed-cut/plant-cut flag from the measured angle,
  and no speed at t0, braking into the cut or apex curvature in the Stage 1 inputs. They are the execution being measured;
  conditioning on them would grade a rounded cut against a softer ghost. Intent enters only through route_ran (kept as input).
  Checked on positions only: within each route the exit direction at +1.0 s has one peak (30-45 degrees right of the approach)
  with a tail, not two clusters.
- GATE, stated before Stage 1: >= 40 players with >= 20 breaks. Why 40: a true Spearman-Brown of 0.70 has a rough 95% interval
  of 0.51-0.89 at n = 40; fewer players could not tell 0.7 from 0.3.
- RESULT: 5,211 breaks in the window, 80 players; 57 players with >= 20 breaks (5,025 breaks; 7-51 games each, median 21).
  GATE PASSED (57 >= 40). At >= 30 breaks: 50 players; >= 40: 40.
- Limits: only breaks the QB waited for are measurable (most hitch/curl breaks come at or after the throw). About a quarter of
  kept breaks are on GO/POST/CROSS/CORNER routes. The angle window is measured from the path including the second after the
  apex, so a cut that comes out under 45 degrees drops out instead of scoring badly. Entry speed at t0 - 1.0 s: median 4.6
  yd/s, 75th percentile 6.5, max 9.2, so the planned 6.5-9.5 yd/s diagnostic sweep covers the top quarter of the data and beyond.
- [x] REVIEWED BY USER: combined angle window, 20-break minimum and detector changes accepted. Stage 2 keeps the mixture mean
      as the primary centre and drive axis; a dominant-component version is a labelled sensitivity that cannot overturn it.
      No "post-apex CEOE" variant. Diagnostic sweep moved from 6.5-9.5 yd/s to the 10th-90th percentile of entry speed.

### Stage 1 - Ghost baseline  (RULES WRITTEN BEFORE ANY FIT; not committed, so no git timestamp)
- Breaks: all breaks in the angle window from players with height, weight and official forty. The 20-break minimum applies
  to player scores in Stage 2, not to fitting the ghost.
- Inputs (pre-break only): combine_height, combine_weight, forty; route_ran one-hot; turn side before mirroring; entry speed
  at t0 - 1.0 s; entry velocity in the canonical frame at t0 - 1.0 s (across and along the approach), which carries the
  entry heading and fades to zero when the receiver is nearly still. Continuous inputs z-scored inside each training fold.
  Not inputs: speed at t0, braking into the cut, o / torso, the measured angles, curvature, anything after t0.
- Targets: canonical (x, y) at t0 + 0.5 s and t0 + 1.0 s, one model per horizon, z-scored inside the training fold for
  fitting and reported in yards.
- Model, fixed: 2 hidden layers of 32 tanh units; K = 3 full-covariance 2D Gaussians, Cholesky with softplus diagonal + 1e-3;
  MixtureSameFamily(Categorical(logits), MultivariateNormal(loc, scale_tril)); loss = NLL. Adam, lr 0.003, weight decay 1e-4,
  batch 256, at most 300 epochs, early stopping (patience 25) on an inner validation split of 20% of training players,
  best epoch restored. Seed 362. fp32, 4 threads. Nothing tuned.
- Cross-fit: 5 folds grouped by player; each break is scored by a model that never saw its player.
- COMPARISON RULE: same network with K = 1. The mixture is used only if its held-out NLL beats K = 1 by at least 0.02 nats
  per break, averaged over the two horizons (0.02 is about two standard errors of a mean NLL gap at ~5,000 breaks). Else K = 1.
- GATE (calibration, on the selected model, both horizons, all held-out breaks pooled): the 50% and 90% highest-density
  regions contain 45-55% and 87-93% of actual positions. Regions by Monte Carlo: 2,000 draws per break; a break is inside the
  q region if its density is at least the (1 - q) quantile of the draws' densities. All four numbers must be inside.
- DIAGNOSTIC (not a gate): entry speed swept over its 10th-90th percentile among IN and OUT breaks, each route separately;
  entry heading set to its median among breaks near that speed (keeps the grid inside real data); size and forty at sample
  medians; average of the 5 fold models. EXPECTED DIRECTION, stated now: higher entry speed puts the predicted mean farther
  along +y and gives a smaller exit angle (wider turn). Reported either way.

STAGE 1 RESULT (notebooks/stepC1_ghost_baseline.ipynb): CALIBRATION GATE FAILED. EXTENSION C STOPS HERE BY ITS OWN RULE.
Sample: 4,407 breaks, 73 players (804 breaks, 7 players dropped: no height, weight or official forty). 52 players have >= 20
breaks (45 have >= 30), not the 57 counted in Stage 0, which did not yet require a Combine record.
Comparison rule: held-out NLL K=1 vs K=3: 0.712 vs 0.615 at 0.5 s, 2.614 vs 2.514 at 1.0 s; mean gap 0.099 nats per break
(SE ~0.013), above the 0.02 margin => K = 3 SELECTED.
Gate on the selected model: 50% region holds 43.9% (0.5 s) and 44.95% (1.0 s) of actual positions, both under the 45% bound;
90% region holds 87.4% and 87.8% (inside 87-93%). The mixture is overconfident on players it has not seen. By fold the 50%
coverage is 41-48% (0.5 s) and 43-52% (1.0 s).
For information only, not the selected model: K = 1 gives 48.4% / 89.0% (0.5 s) and 49.9% / 89.4% (1.0 s), inside all bounds.
Using it would mean changing the comparison rule after seeing the result.
Diagnostic (not a gate): direction as stated beforehand on IN and OUT at both horizons. IN at 1.0 s: mean along +y 2.5 -> 4.6
yd and exit angle 51 -> 42 degrees as entry speed goes 3.1 -> 7.6 yd/s.
Stage 2 (CEOE, reliability), Stage 3 (separation) and Stage 4 (Combine) were not run. Separation data and Combine tracking
were never opened in this extension.

### Stage 1b - POST-HOC DEVIATION, requested by the user after the failed gate  (rules written before the refit)
The stop rule above was overridden by the user. The Stage 1 failure stands as reported. Everything from here on in Extension C
is EXPLORATORY: the method was changed after seeing a gate result, so later results cannot be read as confirmatory.
- Check done first, on held-out predicted parameters only: is there component variance collapse? NO. Smallest Cholesky
  diagonal 0.074 yd (0.5 s) and 0.231 yd (1.0 s); smallest total mixture SD along its tight axis 0.109 yd and 0.390 yd
  (medians 0.178 and 0.585). 48 of 4,407 breaks at 0.5 s and 0 at 1.0 s have a component under 0.05 yd with weight over 5%.
  The miss is a mild, general overconfidence (held-out positions fall in the tails slightly too often at every level).
  => NO VARIANCE FLOOR is added: there is no collapse for it to fix, and its level would be a free choice.
- ONE fix, tried ONCE: temperature scaling of the Cholesky factors. Each fitted model gets one scalar tau; every component's
  L_k becomes tau * L_k (covariance tau^2 * Sigma_k); means and weights untouched. tau minimises NLL on a CALIBRATION set of
  training players used for nothing else: training players are split 60% fit / 20% early stopping / 20% calibration (the
  early-stopping players cannot be reused, since the stopping epoch was already chosen on them). Grid tau = 0.70..1.60 step 0.005.
  The held-out fold is never used. All other settings, folds and the seed are unchanged. Applied to K = 3 and K = 1 alike.
- Same comparison rule (0.02 nats) and the same gate bounds (45-55%, 87-93%, selected model, both horizons). No second fix
  will be tried if this fails.
STAGE 1b RESULT (same notebook, section C1d): GATE PASSED AFTER THE POST-HOC FIX. EXPLORATORY.
tau per fold: K = 3 at 0.5 s 1.005-1.10, at 1.0 s 0.985-1.08. Comparison: K=1 vs K=3 held-out NLL 0.717 vs 0.643 (0.5 s),
2.633 vs 2.531 (1.0 s); mean gap 0.088 => K = 3 selected again. Selected model: 50% region holds 48.7% (0.5 s) and 46.4%
(1.0 s); 90% region holds 89.9% and 89.5%. All four inside the bounds. By fold the 50% coverage is 47-52% and 44-49%.
Cost: fitting on 60% instead of 80% of training players made held-out NLL slightly worse than before the fix (0.643 vs 0.615,
2.531 vs 2.514). No collapse after the fix either (tightest total SD: min 0.125 and 0.344 yd).
Stage 2 inputs, if the user continues: the tempered K = 3 held-out parameters (out/cache_stepC/ghost_h*_K3_T.npz).
- [x] REVIEWED BY USER: continue to Stage 2 on the tempered model. Extension C remains exploratory from Stage 1b on.

### Stage 2 - CEOE and its reliability  (EXPLORATORY; rules written before any CEOE value was computed)
- Per break, from the tempered K = 3 mixture of the fold in which the break's player was held out (parameters stored already
  scaled by that fold's tau): mean mu = sum pi_k mu_k; Sigma_mix = sum pi_k (Sigma_k + mu_k mu_k') - mu mu';
  residual r = actual - mu; drive axis u = mu / |mu|; drift axis n = u turned 90 degrees toward the approach side, (-u_y, u_x).
  CEOE_drive = (r.u) / sqrt(u' Sigma_mix u): positive = farther along the expected exit line than the ghost.
  CEOE_drift = (r.n) / sqrt(n' Sigma_mix n): positive = carried wide of the expected exit line (a rounded cut).
  Four metrics: drive and drift at 0.5 s and at 1.0 s. Also reported, descriptive: each break's level within the ghost cloud.
- Player CEOE = mean over the player's breaks. Players: >= 20 breaks and a Combine record (52).
- Reliability: each player's games are split at random into two halves of equal size (odd counts: one extra game in one
  half), 500 splits, seed 362. Pearson r of the half means across players, averaged over splits, then Spearman-Brown
  2r / (1 + r). 95% interval: 2,000 bootstrap resamples of players over the same 500 splits.
- GATE: Spearman-Brown >= 0.70 (point estimate) for a metric to go forward. Each metric is judged on its own. Metrics that
  fail stop here. If none pass, Extension C ends and Stages 3-4 do not run.
- Sensitivity, labelled, cannot overturn the gate: the same scores built on the dominant component (largest pi_k) instead of
  the mixture mean and total covariance.
STAGE 2 RESULT (notebooks/stepC2_ceoe_reliability.ipynb; exploratory): ONE METRIC PASSED, BARELY. 52 players, 4,228 breaks.
Spearman-Brown (95% interval): drive 0.5 s 0.703 (0.52-0.81) PASS; drive 1.0 s 0.676 (0.51-0.79) FAIL; drift 0.5 s 0.477
(0.16-0.67) FAIL; drift 1.0 s 0.352 (-0.12-0.60) FAIL. The pass is by 0.003 and its interval reaches well below 0.70.
Per-break scores behave: means -0.02 to -0.04, SD 0.98-1.01, no value beyond 5, 0.6-1.0% beyond 3 (normal: 0.3%).
Player level: drive 0.5 s and drive 1.0 s correlate 0.93 (one trait measured twice); drive and drift correlate 0.79 at 0.5 s.
Player drive 0.5 s vs breaks, slot share, entry speed, forty, weight, height: |r| <= 0.12. Season to next season r 0.39
(42 pairs, 31 players). Sensitivity (dominant component): drive 0.5 s 0.697, drive 1.0 s 0.703, drift 0.591 and 0.471; the
two drive metrics swap sides of the line, so which one "passes" is within noise.
By the rule: CEOE_drive at 0.5 s goes forward. Both drift metrics and drive at 1.0 s stop here.

### Stage 3 - Does game CEOE predict separation?  (DRAFT RULES: MUST BE COMMITTED BEFORE ANYTHING BELOW RUNS)
Status: exploratory (see Stage 1b). Separation residuals have not been opened in Extension C.
- Predictor: player CEOE_drive at 0.5 s only (the one metric that passed). CEOE_drift failed Stage 2, so the planned
  secondary test is NOT run. Drive at 1.0 s is not tested either.
- Outcome: player mean separation residual from out/wr_routes_resid.csv (Stage 1 context model; reused, not refit).
- Players: >= 20 breaks with a Combine record (the 52 of Stage 2) AND >= 20 routes with a residual. The count is fixed
  when the file is first opened and is not changed afterwards.
- Shared-play noise: a player's games (any game with a break or a residual route) are split at random into two halves, 500
  splits, seed 362. In each split: CEOE from half A against mean residual from half B, and CEOE from half B against mean
  residual from half A. A player-split with no break or no route in a half is left out of that pairing.
- Statistic: weighted least-squares slope of mean residual on CEOE, weights 1 / (t2 + s2 / n) with n = residual routes in that
  half and t2 = 0.0124, s2 = 4.051 from Step 3. The two pairings are averaged, then averaged over the 500 splits. Also
  reported: the same as a weighted correlation.
- PRIMARY TEST (only one): the slope is positive, one-sided. Permutation: each player's CEOE values (all splits together)
  are reassigned to another player, 9999 shuffles, seed 362. p < 0.05 decides.
- SIMULATION FIRST, before real residuals are read: fake residuals on the real players, real break and route counts per game
  (key columns only), real CEOE values, Normal noise with t2 and s2 above. Worlds: no effect; planted effects where true skill
  = b * (true CEOE) + rest, for a grid of correlations between true CEOE and true skill (0.2 to 0.8). Report false-positive
  rate (target <= 0.064 at 1,000 runs, as in Step 4) and power, and the smallest correlation with 80% power. If the
  false-positive rate is above 0.064 the test is fixed on synthetic data before real outcomes are read.
- READING THE RESULT, FIXED NOW: p < 0.05 with a positive slope => in this sample, receivers with higher drive CEOE also had
  higher separation residuals; exploratory, needs confirmation on new data. Anything else => no detectable link; effects below
  the simulated minimum are not ruled out. Either way the Stage 2 reliability was marginal (0.70, interval 0.52-0.81) and the
  ghost was changed after a failed gate; both are stated beside the result.
- Not done: no other CEOE metric, no extra covariates, no re-test of Step 5, no ranking of players.
- [x] Committed in d627546.

### Stage 3 - AMENDED PROTOCOL  (requested by the user AFTER d627546 and BEFORE any real residual was read; must be committed
### before unblinding; replaces the primary test above)
State when amended: only fake residuals had been used. The first simulation was stopped after its no-effect world
(false-positive rate 0.044 at 1,000 runs for the d627546 statistic). src/stepC3_separation.py reads `resid` only in real_test().
- Cohort: the 52 players with >= 20 breaks and a Combine record (all have >= 20 residual routes). One predictor: drive at 0.5 s.
  No test on drift 0.5 s, drive 1.0 s or drift 1.0 s.
- Cross-split, unchanged: each player's games split in two at random, 500 splits, seed 362. Direction 1: drive from half A
  against mean residual from half B. Direction 2: drive from half B against mean residual from half A.
- NEW, shrinkage of the predictor: half-level drive is shrunk toward 0 by n / (n + k), n = breaks in that half,
  k = s_c^2 / t_c^2, where t_c^2 (covariance of half means) and s_c^2 (per-break noise from half differences) are measured on
  CEOE alone over the same 500 splits. No outcome is involved.
- Target weights, unchanged: 1 / (t2 + s2 / n), n = residual routes in the target half, t2 = 0.0124, s2 = 4.051.
- NEW, models: M0 = intercept + height + weight + forty (z-scored over the cohort) + slot share and mean entry speed of the
  player's breaks in the PREDICTOR half. M1 = M0 + shrunk drive. Weighted least squares in each direction of each split.
- PRIMARY TEST (one, 1 df): the coefficient of drive in M1 is positive, one-sided. Statistic = that coefficient averaged over
  both directions and the 500 splits. Inference by permutation, not by clustered standard errors: each player's drive values
  (both halves, all splits) are reassigned to another player, 9999 shuffles, seed 362; p < 0.05 decides. Reason: the two
  directions and the 500 splits reuse the same players, so their errors are not independent; shuffling whole players keeps
  each player's rows together, which is what clustering by nfl_id is for, and its false-positive rate is checked by simulation.
- Reported beside it, not deciding:
  a. the d627546 test (bivariate slope, no covariates, no shrinkage) with its own permutation p, since it was the committed primary;
  b. r_cross = weighted correlation of opposite-half drive and target-half mean residual, and the disattenuated value
     r_cross / sqrt(r_x * r_y), r_x = 0.542 (Stage 2 half reliability), r_y = split-half correlation of the residual means in
     the same splits. With reliabilities near 0.5 this ratio is very noisy and can pass 1; descriptive only;
  c. leave-one-player-out weighted MSE of M0 minus M1 and the matching plug-in Gaussian ELPD difference, averaged over
     directions and splits;
  d. appendix sensitivity: drive replaced by 0.5 * (drive 0.5 s + drive 1.0 s), same test;
  e. labelled secondary: all players with a Combine record and at least one break (73), same models; shrinkage handles small counts.
- SIMULATION BEFORE UNBLINDING (fake residuals; real players, counts, covariates): no-effect world on the real drive values;
  worlds with simulated drive and planted latent correlation rho between true drive and true separation skill:
  0, 0.25, 0.35, 0.45, and 0.6, 0.8, 1.0 to find where power reaches 80%. 60 splits and 199 shuffles per run; 1,000 runs for
  the two no-effect worlds, 400 for the others. Report: false-positive rate (limit 0.064), power, the smallest rho with 80%
  power and its size in yards (rho * 0.111 yd of true separation skill per SD of true drive), and LOPO differences.
- READING THE RESULT: as in d627546, applied to the primary test above. Exploratory either way.
SIMULATION RESULT (fake residuals only; notebooks/stepC3_ceoe_vs_separation.ipynb, built without the real-test section):
Type I error of the primary test 0.032 (real drive values, 1,000 runs) and 0.050 (simulated drive, rho = 0), under the 0.064
limit. Power of the primary test: rho 0.25 -> 0.21, 0.35 -> 0.36, 0.45 -> 0.55, 0.60 -> 0.83, 0.80 -> 0.97, 1.00 -> 1.00.
Smallest planted rho with >= 80% power: 0.60 (between 0.45 and 0.60), i.e. about 0.067 yd of true separation skill per SD of
true drive. The bivariate test has the same Type I error (0.033, 0.050) and slightly more power (0.63 at rho 0.45).
Leave-one-player-out differences are weak detectors: mean dMSE is negative below rho 0.35 and positive in only 56% of runs
at rho 0.45, so they stay descriptive. A null in the real test rules out only rho of about 0.6 and above.
- [x] Amendment and simulation committed (user approved, 2026-11-17) before real_test() runs.

### Stage 3 - RESULT (real separation residuals read once, after commit 4d8c5ca)
PRIMARY (52 players, drive 0.5 s, M1 coefficient, one-sided player permutation, 9,999 shuffles):
slope 0.0608 yd per unit of shrunk drive, p = 0.2857 -> NO DETECTABLE LINK between drive CEOE and the separation residual.
Also reported, not deciding: bivariate slope 0.0518 (p = 0.3329); r_cross 0.047; target half reliability r_y_half 0.366;
disattenuated r 0.106; LOPO dMSE (M0 - M1) -0.0009, dELPD -0.837 (M1 not better out of sample). Shrinkage k = 22.0 breaks.
Power beside it (from the simulation): 0.21 / 0.36 / 0.55 / 0.83 at latent rho 0.25 / 0.35 / 0.45 / 0.60. The null rules out
only latent correlations of about 0.6 and above (about 0.067 yd of separation skill per SD of true drive); smaller links
are not ruled out. The disattenuated point estimate (0.11) lies well inside the range the test could not detect.
APPENDIX (labelled, cannot overturn): composite drive slope 0.0817, p = 0.2319, r_cross 0.060; all 73 players slope 0.0748,
p = 0.3348, r_cross 0.041. Same direction, none below 0.05.

### Stage 4 - RULES (secondary question; written before Combine tracking is opened)
QUESTION: is the cornering a receiver shows in Combine drills the same trait as his game drive CEOE at 0.5 s (the only
game metric that passed reliability)? Separation is not used. Exploratory: the game score rests on the post-hoc ghost.
STATED UP FRONT: Combine reliability is expected to be about 0.1-0.3, so a wide interval for the latent correlation is a
valid answer, not a failure.
DATA AND REPS
- combine_tracking for drills COMEBACK, CURL, SLOT_STRIKE only, read one draft year at a time with usecols. No `o`.
- Per rep: same Savitzky-Golay smoothing (order 2, window 5) and largest-chord-turn apex as Stage 0, speed >= 1.5 yd/s,
  apex a local max, full +-0.5 s around it inside the rep. No game angle window: the drill fixes the route.
  Detector settings may be changed from trajectory plots only, before any Combine value is joined to game drive; each change
  logged here with its reason. If plots show a drill where the receiver settles instead of driving out (exit speed near
  zero by design), that drill is dropped or its exit horizon changed, decided from plots and logged.
- Defective reps (no apex found, missing frames, window cut off) are dropped one by one. Exclusion counts by drill, year
  and reason are saved to out/stepC4_rep_audit.csv. A player's other reps stay.
PRIMARY METRIC (one, to avoid multiplicity)
- Speed retention per rep: smoothed speed at apex + 0.5 s divided by smoothed speed at apex - 0.5 s.
- z-scored within drill x draft year. Every player runs the same designed cut in a drill, so this removes the drill's
  angle (a 120-degree comeback is not compared with a shallow cut).
- Not adjusted for the rep's measured cut angle or braking impulse: both are produced by the cut itself (a rounded cut
  has a smaller measured angle and keeps more speed), as decided for the ghost in Stage 1. Their correlation with the
  metric is reported descriptively.
- Adjusted inside the model for height, weight, forty and the rep's entry speed (entry speed is a ghost input on the game
  side, so both sides are judged beyond size, speed and how fast the player arrived).
- Sensitivity only (labelled): minimum speed within +-0.3 s of the apex, z-scored the same way.
COMBINE-SIDE CHECKS (computed and reported before any Combine value is joined to game drive)
- Split-half reliability of the adjusted metric: reps split at random within each player and drill, 500 splits,
  Spearman-Brown, player bootstrap interval. Reported, not a gate (low reliability is expected and stated above).
- Correlation of player mean metric with height, weight, forty, entry speed, and with measured cut angle.
MODEL (PyMC + nutpie; cmdstanpy if too slow)
- Each player i has latent traits (theta_C, theta_G) ~ bivariate normal, SDs half-normal(1), correlation rho with LKJ(2).
- Combine rep r in drill d: z_ir = b_d + gamma' x_i + gamma_e * entry_ir + theta_C,i + e_ir, e_ir ~ N(0, sigma_d^2),
  x_i = standardized height, weight, forty. Normal(0, 1) priors on b and gamma; sigma_d half-normal(1).
- Game side: player mean drive_05 = mu_G + theta_G,i + u_i, u_i ~ N(0, s_c^2 / n_i), s_c^2 = 0.904 (Stage 3), n_i = breaks.
  The known noise does the precision weighting; no separate weights.
- Non-centered. 4 chains, 1,000 tune + 1,000 draws, target_accept 0.9; the only allowed fix is target_accept 0.99.
- Output: posterior of rho (median, 95% interval, P(rho > 0)), and the model-implied Combine reliability.
SAMPLE: all players with >= 1 game break, a Combine record (height, weight, forty) and >= 1 kept rep (up to 73).
Sensitivity (labelled): the locked 52.
BEFORE THE REAL FIT
- Prior predictive: simulated z-scores and drive means fall in a plausible range (|z| mostly < 3).
- Fake data on the real players, rep counts and break counts, rho planted at 0, 0.3, 0.6 (100 fits each, seed 362):
  95% interval coverage must be 0.90-0.99 at each rho; report mean interval width.
GATES (a failure stops the stage): fake-data coverage outside 0.90-0.99; on the real fit R-hat >= 1.01 or any divergence
after the target_accept fix.
MODEL COMPARISON (reported, not deciding): free rho vs rho = 0, ELPD leaving out whole players (10 folds) and whole draft classes.
READING THE RESULT: the posterior of rho is reported beside the fake-data interval widths. An interval spanning 0 means
this sample cannot tell whether Combine cornering and game drive share a trait; it is not evidence that they do not.
- [x] Rules committed (user approved, 2026-11-17) before Combine tracking is opened.

### Stage 4 - DETECTOR CHANGES FROM TRAJECTORY PLOTS (out/stepC4_detector_check.png; no game drive joined)
Data: drill names are COMEBACK_ROUTE_RIGHT, CURL_ROUTE_RIGHT, SLOT_STRIKE_ROUTE_LEFT (drill_type SKILL_DRILLS_WR);
322 reps, 106 players, draft years 2023-2025; no snap/pass events, so a rep is one (event_id, nfl_id, drill, attempt) trace.
1. Speed floor 1.5 yd/s removed. Reason: on COMEBACK and SLOT_STRIKE many receivers drop below 1.5 yd/s at the plant, so
   the floor skipped the real cut (apex landed after it, or the rep failed as apex_on_edge: 90 of 102 SLOT_STRIKE reps).
   The floor dropped hard-stopping reps, a selection on execution. The chord turn uses displacements, so it stays finite.
2. Apex searched only from the stem's top speed to 2.0 s after it. Reason: the largest turns otherwise fell in the
   standing-start wobble (speed near 0 in the first 0.7 s) or in later turns after the drill.
3. Stem top speed = first local speed maximum above 3.0 yd/s (first tried: fastest frame in the first 3.0 s; one
   SLOT_STRIKE receiver was already re-accelerating after the plant at 3.0 s, so the apex landed after the cut).
Result: 316 of 322 reps kept (5 CURL apex_on_edge, 1 SLOT_STRIKE without a stem peak); out/stepC4_rep_audit.csv.
FOUND IN THE DATA, NEEDS A DECISION BEFORE GOING ON (not outcome-driven; no game value joined):
a. 286 of 301 player-drills have ONE rep. The committed Combine reliability (reps split within player and drill) cannot be
   computed. Proposed: consistency across the three drills (players with all three drills), plus the model-implied
   reliability.
b. COMEBACK has two cut styles: 35 of 110 reps stop and pivot (turn ~140 deg, apex speed ~0.4 yd/s, retention 0.65);
   75 round the cut (turn ~43 deg, apex speed ~3.0, retention 0.83). Retention ranks rounding above a hard stop on a
   comeback, where a hard stop may be the coached technique. CURL (5 pivots of 105) and SLOT_STRIKE (both styles ~1.00)
   do not show this.
DECISIONS (user, 2026-11-17, before any Combine value is joined to game drive; these replace the committed rules where
they differ):
- PRIMARY PREDICTOR: speed retention, z-scored within drill x draft year, from CURL and SLOT_STRIKE reps only. The reps
  enter the latent model directly (one shared Combine trait, a noise SD per drill), so a player's Combine score is a
  precision-weighted average of his reps: more reps and less noisy drills count more. Covariates as before.
  Sample: every player with >= 1 game break, a Combine record and >= 1 kept CURL or SLOT_STRIKE rep. Sensitivity: locked 52.
- RELIABILITY (replaces the within-drill split-half, impossible with one rep per drill): cross-drill consistency of the
  covariate-adjusted z-scores, (i) all three drills, players with all three (61 of the 73), as an ICC(1) with player
  bootstrap interval; (ii) CURL vs SLOT_STRIKE correlation, players with both. Reported beside the model-implied Combine
  reliability. Not a gate.
- LABELLED SENSITIVITY (cannot overturn the primary): the same model with COMEBACK reps added (all three drills), to show
  whether including the two-style drill changes the posterior of rho.
- Everything else in the committed Stage 4 rules is unchanged (model, priors, fake-data coverage gate 0.90-0.99 at
  rho 0 / 0.3 / 0.6, R-hat < 1.01 and zero divergences, model comparison, reading rule).

### Stage 4 - COMBINE-ONLY CHECKS, PRIOR PREDICTIVE, FAKE DATA (no game drive value read; src/stepC4_model.py)
COMBINE-ONLY (covariate-adjusted z of speed retention; not a gate):
- 3-drill ICC(1), 61 players with all three drills: 0.079 (bootstrap 95%: -0.053 to 0.206).
- CURL vs SLOT_STRIKE correlation, 65 players with both: 0.129 (-0.089 to 0.316).
- Player mean z (CURL + SLOT_STRIKE) correlates with: entry speed -0.33, weight 0.14, height 0.13, forty 0.08,
  measured turn -0.02. Sample: 72 players, 138 reps (CURL 71, SLOT_STRIKE 67).
PRIOR CHANGE (from the prior predictive only): the committed N(0, 1) / half-N(1) priors put 23% of simulated rep z beyond
|3| and player drive means out to +-3.7 (real z has SD 1 by construction; drive player SD ~0.2-0.3). Tightened to
b N(0, 0.5), gamma N(0, 0.3), gamma_entry N(0, 0.5), sigma half-N(1), trait SDs half-N(0.5), mu_G N(0, 0.5); LKJ(2)
unchanged. Prior predictive after: 4.5% of rep z beyond |3|, drive means 1st-99th percentile -1.9 to 2.0,
rho prior 1st-99th -0.90 to 0.86.
FAKE-DATA GATE (100 fits per planted rho; per-rep trait share 0.2; out/stepC4_fake_primary.csv):
  rho 0.0: coverage 0.99, mean 95% width 1.15, median estimate -0.02
  rho 0.3: coverage 0.99, mean 95% width 1.08, median estimate 0.23
  rho 0.6: coverage 0.99, mean 95% width 1.00, median estimate 0.49
  -> coverage inside 0.90-0.99: PASS. The intervals are about as wide as the prior: this sample can say little about rho.
DIAGNOSTICS PROBLEM FOUND ON FAKE DATA: with the committed sampler (1,000 tune + 1,000 draws), 77-89% of fake fits had
max R-hat >= 1.01. The slow parameter is rho (ESS ~230 of 4,000); target_accept 0.99 does not help (median R-hat for
rho 1.016 both ways), because rho is barely identified when the Combine trait SD is near 0, so chains wander slowly. On
10 fake fits, 2,000 tune + 5,000 draws gave max R-hat 1.001-1.007 in all 10 (one fit had 2 divergences).
- [x] USER DECISION (2026-11-17): 4 chains x (2,000 tune + 5,000 draws), target_accept 0.9; refit at 0.99 only if a fit has
      divergences > 0. The 300-fit fake-data gate is rerun under these settings (the 1,000-draw run is kept as
      out/stepC4_fake_primary_1000draws.csv). Added benchmark check (user): across the 300 fake fits, max R-hat < 1.01 and
      min bulk and tail ESS > 400 over rho, trait SDs, b, gamma, gamma_entry, sigma, mu_G. Then one real fit, reported as
      rho mean, SD, 90% and 95% HDI, beside the COMEBACK-included sensitivity fit (and the locked-52 sensitivity).
      Model comparison (free rho vs rho = 0, held-out ELPD of game drive, whole players in 10 folds and whole draft
      classes) is reported, not deciding.

### Stage 4 - FAKE-DATA GATE RESULT (2,000 + 5,000 sampler; out/stepC4_fake_primary.csv): FAILED. Real fit NOT run.
(First 84 fits ran with per-player draws stored and hit a memory error; the remaining 216 stored only the summary
parameters. Settings and seeds identical.)
  rho 0.0: coverage 1.00, mean 95% width 1.16, median estimate -0.01, max R-hat 1.018, min bulk ESS 360, min tail ESS 204
  rho 0.3: coverage 0.99, mean 95% width 1.07, median estimate 0.24, max R-hat 1.019, min bulk ESS 366, min tail ESS 569
  rho 0.6: coverage 0.99, mean 95% width 1.00, median estimate 0.48, max R-hat 1.013, min bulk ESS 497, min tail ESS 541
- COVERAGE GATE (0.90-0.99 at every rho): FAIL at rho 0 (1.00, 100 of 100 intervals). Over-coverage: intervals are about
  as wide as the prior, which is centred on 0.
- BENCHMARK (max R-hat < 1.01, bulk and tail ESS > 400 in every fit): FAIL in 15 of 300 fits (R-hat 1.010-1.019 in 15;
  bulk ESS < 400 in 3; tail ESS < 400 in 1; one fit had 25 divergences at target_accept 0.99).
- Per the study rules the stage stops here: no game drive value was read for Stage 4 and the gate is not adjusted.
- What the fake data already shows: with 72 players and ~2 Combine reps each, the posterior of rho is about as wide as the
  prior at every planted value (95% width 1.0-1.16 on a scale of 2), so this sample cannot resolve the latent correlation.
- [x] USER DECISION (2026-11-17): stop Stage 4 here (no override). STAGE 4 RESULT: Combine cornering (speed retention) is
  barely consistent across drills (3-drill ICC 0.079, -0.05 to 0.21; CURL vs SLOT_STRIKE r 0.13, -0.09 to 0.32), and the
  fake-data gate failed, so the real fit was not run. This sample cannot tell whether Combine cornering and game drive
  CEOE share a trait; that is not evidence that they do not. Notebook: notebooks/stepC4_combine_vs_game.ipynb
  (real-fit section built only with --real; not built). Extension C ends here.

## Step 6 - External checks
RULES WRITTEN 2026-12-07, BEFORE EITHER NEW CHECK RAN (not committed first, so no git timestamp). Descriptive only:
no check here can change the Step 5 result.
- 6a NGS score: Spearman correlation of ngs_athleticism_score with peak_speed, t10to30, forty, height, weight; Combine
  WRs with both values; 95% interval from 2,000 bootstrap resamples of players (seed 362).
- 6b Careers: the 69 players of Step 5. Spearman correlation of the Step 3 shrunken skill score with career_games_started
  and career_offensive_snaps, both ranked WITHIN draft class (classes differ in seasons played); same bootstrap.
  Pro Bowl: count only. Caveat stated now: not independent checks, since routes (which weight the skill score) are
  themselves part of snaps and starts.
- [x] Tracking 40 vs official 40 on 2025 (done in 1d).
- [x] Synthetic planted-effect results (Step 4).
- [x] ngs_athleticism_score vs tracking features and M0 (src/step6_external_checks.py, out/step6_external_checks.csv).
      Spearman: forty -0.72, t10to30 -0.67, peak_speed +0.53, weight +0.24, height +0.14 (n 94-107).
- [x] Skill score vs careers, ranked within draft class, n 69: games started -0.07 (95% -0.29 to 0.18), offensive snaps
      -0.11 (-0.33 to 0.14). No detectable relationship. Pro Bowl: 2 of 69, not analysed.
- [ ] Public NFL leaderboards (UNVERIFIED - need user to paste or approve a fetch).

## Step 7 - Writeup  DONE: Final_Report_Group2.docx (src/build_final_report.py)
- Report reliability table, calibration plot, skill-score reliability, M0 vs M1 with CI and permutation p,
  simulation results, and a plain statement of what n ~ 90 can and cannot show.
