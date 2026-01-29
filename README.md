# IPL First Innings Score Prediction Application

**Post-12-Overs Prediction Model**

## Project Purpose

This application predicts the **final first-innings total score** in an IPL T20 match **after 12 overs** have been completed.

It uses the current match situation at the end of the 12th over (runs scored, wickets lost, run rate, venue context, teams involved, etc.) to forecast the likely total at the end of 20 overs.

**Important**: This is **not** a pre-match predictor — it is designed for in-match / mid-innings projection (after powerplay + middle overs phase, i.e., after 12 overs ≈ 60% of innings completed).

## Prediction Task

- **Target**: Final first innings total runs (integer regression)
- **Input point**: After exactly 12 overs have been bowled
- **Typical context at prediction time**:
  - ~60–75% of innings completed (depending on run rate)
  - Powerplay + middle overs done → death overs (13–20) remain
  - Remaining resources: 8 overs + (10 – wickets fallen) wickets

## Features Used for Prediction

The model uses the following input features (collected / calculated at the end of the 12th over):

| Feature              | Description                                                           | Type        | Example / Typical Range                      |
| -------------------- | --------------------------------------------------------------------- | ----------- | -------------------------------------------- |
| `season`             | IPL season/year (affects scoring trends, rules, ball type, etc.)      | Categorical | 2023, 2024, 2025                             |
| `runs_after_12`      | Total runs scored in the first 12 overs                               | Numeric     | 90–140 (avg ~110–125 in recent IPL)          |
| `wickets_after_12`   | Total wickets lost in the first 12 overs                              | Numeric     | 0–6 (avg ~2.5–3.5)                           |
| `current_rr`         | Current run rate after 12 overs (runs / 12)                           | Numeric     | 7.0–11.5                                     |
| `wickets_in_hand`    | Remaining wickets (10 – wickets_after_12)                             | Numeric     | 4–10                                         |
| `projected_same_rr`  | Projected total if current run rate continues for remaining 8 overs   | Numeric     | calculated: runs_after_12 + (current_rr × 8) |
| `venue`              | Stadium / venue name                                                  | Categorical | M Chinnaswamy, Eden Gardens                  |
| `batting_team`       | Team currently batting                                                | Categorical | MI, CSK, RCB, etc.                           |
| `bowling_team`       | Team currently bowling                                                | Categorical | KKR, SRH, PBKS, etc.                         |
| `toss_decision`      | Toss winner's decision (bat / field)                                  | Categorical | bat / field                                  |
| `city`               | City where match is played                                            | Categorical | Mumbai, Chennai, Bengaluru                   |
| `batted_first`       | Whether the current batting team batted first (1/0)                   | Binary      | 1 / 0                                        |
| `venue_full_avg`     | Historical average first-innings score at this venue (fallback 165)   | Numeric     | 155–185 (venue-specific)                     |
| `batting_recent_avg` | Recent first-innings average score by the batting team (fallback 165) | Numeric     | 160–180 (team-specific)                      |

## Model Information

- **Models trained & compared**:
  - XGBoost
  - **CatBoost** (selected — showed better performance)

- **Why CatBoost was chosen**:
  - Superior handling of categorical features (venue, teams, toss_decision, season) without manual encoding
  - Better RMSE / MAE / R² on validation/test sets
  - More robust to mid-sized tabular cricket data

- **Final model file**: `models/ipl_final_score_predictor_best.pkl`

## How the Application Works (Typical Flow)

1. User inputs / system fetches match situation after 12 overs
2. Features are prepared (including venue_avg, batting_recent_avg lookups)
3. CatBoost model predicts final total
4. Output: Predicted score + optional confidence / range (if quantile model used)

## Realistic Expectations

- In modern IPL (2022–2025), first innings totals often range from **160–220+**
- After 12 overs, teams are usually at **100–140 runs** with **2–5 wickets** lost
- Death overs acceleration varies hugely → model learns from historical patterns
- High error possible in extreme cases (exceptional batting collapses / death-over hitting)
