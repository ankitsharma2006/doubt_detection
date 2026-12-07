# Dataset Inputs Required for Accuracy Calculation

## 1. Feature Inputs (Extracted Automatically by the System)

| Column | Type | Description |
|---|---|---|
| `participant_id` | string | Unique ID per person (e.g. P01, P02…) |
| `session_id` | string | Session number for that participant |
| `timestamp` | datetime | When the state transition occurred |
| `ear` | float | Smoothed Eye Aspect Ratio (average of left and right eye) |
| `brow` | float | Normalized brow height — AU4 proxy (inner brow to nose root distance ÷ face width) |
| `lip_dep` | float | Lip corner depression — AU15 proxy (lip corner y-offset from chin landmark) |
| `chin_raise` | float | Chin raise distance — AU17 proxy (chin to lower lip distance ÷ face width) |
| `gaze_x` | float | Horizontal gaze offset (iris position relative to eye bounding box) |
| `gaze_y` | float | Vertical gaze offset (iris position relative to eye bounding box) |
| `gaze_variance` | float | Var(gaze_x) + Var(gaze_y) computed over a rolling 30-frame window |
| `au4_active` | bool | True when brow height < θ_brow (brow lowered past personalized threshold) |
| `au7_active` | bool | True when θ_lid_droop < EAR < θ_lid_tight (lid tightened) |
| `au15_active` | bool | True when lip_dep > θ_lip (lip corners depressed) |
| `au17_active` | bool | True when chin_raise < θ_chin (chin raised) |
| `au43_active` | bool | True when EAR < θ_lid_droop (eyelid droop / drowsiness) |
| `active_saccades` | bool | True when gaze_variance > 1.5 × baseline gaze variance |
| `predicted_state` | string | The cognitive state classified by the system's disambiguation matrix |

## 2. Ground Truth Label (Provided by Human)

| Column | Type | Description |
|---|---|---|
| `actual_state` | string | The cognitive state the participant was **actually** experiencing, confirmed by the participant or an expert observer |

### The 4 Valid Labels

| Label | Meaning | How the Participant Reports It |
|---|---|---|
| Neutral | Normal resting state, no confusion, no deep focus | "I was just sitting normally / relaxed" |
| Productive Struggle | Thinking hard, actively working through a problem, making progress | "I was focused and working through it" |
| Unresolved Doubt | Stuck, confused, doesn't know what to do next | "I was confused / stuck / didn't understand" |
| Drift / Droop (Off-task) | Zoned out, bored, distracted, looking away | "I was distracted / not paying attention / zoned out" |

## 3. Personalized Calibration Thresholds (Per Participant)

Each participant's 5-second calibration session produces these thresholds. They are needed to understand the AU activation flags.

| Threshold | Formula |
|---|---|
| θ_brow | μ_brow − 1.0 × σ_brow |
| θ_lid_tight | μ_EAR − 1.0 × σ_EAR |
| θ_lid_droop | μ_EAR − 2.5 × σ_EAR |
| θ_lip | μ_lip + 1.5 × σ_lip |
| θ_chin | μ_chin − 1.5 × σ_chin |
| V_gaze_baseline | Var(gaze_x) + Var(gaze_y) during calibration |
| μ_gx, μ_gy | Mean gaze position during calibration |

## 4. Minimum Dataset Size

| Requirement | Minimum | Recommended |
|---|---|---|
| Participants | 10 | 20–30 |
| Sessions per participant | 2 (1 baseline + 1 scaffolded) | 3–5 |
| Verified samples per participant | 20–30 state transitions | 50+ |
| Total verified rows in dataset | 200–300 | 500–1000 |
| Minimum samples per state label | 15–20 each | 50+ each |

## 5. Ground Truth Collection Methods

| Method | Procedure |
|---|---|
| Self-report (simplest) | Every 30–60 seconds, or on each state transition, the participant clicks ✓ (system was correct) or selects the true state (system was wrong) using the dashboard's Verify Predictions panel |
| Think-aloud | Participant narrates their mental state aloud during the session; an observer codes each segment into one of the 4 labels |
| Expert annotation (post-hoc) | Record the full session video; a trained observer watches back and labels each state transition segment |

## 6. Example Dataset Rows

```csv
participant_id,session_id,timestamp,ear,brow,lip_dep,chin_raise,gaze_x,gaze_y,gaze_variance,au4_active,au7_active,au15_active,au17_active,au43_active,active_saccades,predicted_state,actual_state
P01,S1,2026-10-20 10:05:12,0.28,0.41,0.02,0.18,0.45,0.52,0.003,False,False,False,False,False,False,Neutral,Neutral
P01,S1,2026-10-20 10:06:45,0.24,0.34,0.03,0.15,0.44,0.51,0.008,True,True,False,False,False,True,Productive Struggle,Productive Struggle
P01,S1,2026-10-20 10:08:30,0.25,0.33,0.04,0.14,0.44,0.50,0.001,True,False,False,False,False,False,Unresolved Doubt,Unresolved Doubt
P01,S1,2026-10-20 10:12:10,0.19,0.40,0.02,0.17,0.60,0.70,0.025,False,False,False,False,True,False,Drift / Droop (Off-task),Neutral
P02,S1,2026-10-20 11:01:05,0.30,0.38,0.01,0.19,0.46,0.53,0.002,False,False,False,False,False,False,Neutral,Neutral
P02,S1,2026-10-20 11:03:22,0.22,0.31,0.05,0.13,0.43,0.49,0.001,True,True,True,True,False,False,Unresolved Doubt,Unresolved Doubt
P02,S1,2026-10-20 11:05:50,0.26,0.35,0.02,0.16,0.50,0.55,0.012,True,False,False,False,False,True,Productive Struggle,Neutral
P03,S1,2026-10-20 14:10:00,0.18,0.42,0.01,0.20,0.65,0.72,0.030,False,False,False,False,True,False,Drift / Droop (Off-task),Drift / Droop (Off-task)
```

- Row 4: System predicted "Drift / Droop" but participant was actually "Neutral" → **incorrect prediction**
- Row 7: System predicted "Productive Struggle" but participant was actually "Neutral" → **incorrect prediction**
- All other rows: predicted matches actual → **correct predictions**

## 7. Accuracy Calculation

**Overall accuracy:**

```
Accuracy (%) = (Number of rows where predicted_state == actual_state) / (Total verified rows) × 100
```

For the 8 example rows above: 6 correct out of 8 = 75.0%

**Per-state accuracy:**

```
State Accuracy (%) = (Correct predictions for that state) / (Total predictions for that state) × 100
```

Example per-state breakdown from the 8 rows:

| State | Total Predicted | Correct | Accuracy |
|---|---|---|---|
| Neutral | 2 | 2 | 100.0% |
| Productive Struggle | 2 | 1 | 50.0% |
| Unresolved Doubt | 2 | 2 | 100.0% |
| Drift / Droop (Off-task) | 2 | 1 | 50.0% |
| **Overall** | **8** | **6** | **75.0%** |

For the claimed 87% accuracy: out of 300 verified samples, 261 would need to be correct and 39 wrong.
