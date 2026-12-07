# Optical Doubt-Detection and Pre-Emptive Cognitive Scaffolding System
## Implementation: Phases 1 to 6

This repository implements the full Optical Doubt-Detection pipeline: per-user calibration, real-time optical sensing, doubt vs. deep-focus disambiguation, pre-emptive scaffolding, contextual-bandit feedback, and experimental validation logging (including the research CSV export schema).

### Requirements

Install the dependencies using pip:
```bash
pip install -r requirements.txt
```

### Running the System

Start the web dashboard:
```bash
python app.py
```

Then open the local URL shown in the terminal (typically `http://127.0.0.1:5000`).

### Automatic State Stability

The dashboard reports agreement for the current predicted state across the last 30 analyzed frames. The score is hidden until a full window is available and resets when the face is lost. This gives an automatic indication of prediction flicker, but it is not a measure of correctness or detection accuracy. Accuracy requires comparing predictions with independent ground-truth labels.

### Manual Accuracy Labels

On the dashboard, use **Manual Accuracy Labels** to mark the state you are actually in against the system’s current prediction. Each label is written into the session log (`Predicted_State`, `Actual_State`, `Correct`). **Download Log (CSV)** gives the full participant log (`S1.csv`, `S2.csv`, …); **Download Accuracy CSV** gives the per-participant summary row.

### Research Datasets

The `results_datasets/` folder holds the participant session logs used for the paper (`S1.csv`–`S25.csv`), collected from 25 participants. The corresponding per-participant accuracy table is in `S1-S25__accuracy_summary.csv` at the repo root.

### Implementation Details

The system uses `mediapipe` for dense face mesh and iris tracking to achieve real-time optical sensing without external hardware.

#### Phase 1: Per-User Baseline Calibration
- The system starts in a `CALIBRATION` state.
- It collects 150 frames (~5 seconds) of resting facial geometry, natural blink rate (Eye Aspect Ratio), and habitual gaze variance.
- It dynamically calculates individualized thresholds (`theta_brow`, `theta_lid_tight`, `theta_lid_droop`, and baseline gaze variance).

#### Phase 2: Real-Time Optical Sensing
- Continuously extracts facial action units based on the calibrated thresholds:
  - **AU4 (Brow Lowerer):** Distance between inner eyebrows and nose bridge.
  - **AU7 (Lid Tightener) / AU43 (Eyelid Droop):** Analyzed via Eye Aspect Ratio (EAR).
- Computes the gaze vector using Iris landmarks relative to the eye bounding box.
- Calculates micro-saccade frequency by tracking the variance of the gaze vector over a rolling 30-frame window.

#### Phase 3: Doubt versus Deep-Focus Disambiguation
- Implements the **Pure Optical Disambiguation Matrix**:
  - `AU4 Active` + `Active Micro-saccades` (High gaze variance) = **Productive Struggle (Deep Focus)**
  - `AU4 Active` + `Spatial Gaze Freezing` (Low gaze variance) = **Unresolved Doubt (Impasse)**
- Output is displayed directly on the video feed in real-time.

#### Phase 4: Pre-Emptive Cognitive Scaffolding
- If "Unresolved Doubt" is sustained beyond the `DOUBT_TRIGGER_THRESHOLD`, the system pre-emptively renders a "System Hint" box on the screen.
- Scaffolding intervenes dynamically before the user progresses into full task abandonment.

#### Phase 5: Adaptive Feedback Loop
- **Gaze-Gated Habituation Suppression:** The system measures if your gaze intersects with the intervention prompt. It clears the prompt and considers the intervention "engaged" only when looked at.
- **Contextual Bandit Engine:** Uses an Epsilon-Greedy reinforcement learning loop to choose between interventions (e.g., "Decompose Task", "Conceptual Link", "Take a Breath").
- **Automatic Modality Rotation:** If you repeatedly disregard a hint type (gaze does not engage for 10s consecutively), the engine forces exploration to rotate the hint modality.

#### Phase 6: Experimental Validation
- The system automatically compiles a session CSV log (`experimental_validation_log.csv`) in the same schema used by the research validation datasets (`results_datasets/S1.csv`–`S25.csv`).
- Set the **Participant** ID on the dashboard (e.g. `S1`). There are two downloads:
  - **Download Log (CSV)** — the full per-event session log, saved as `S1.csv`, `S2.csv`, etc. (same row format as the participant result files).
  - **Download Accuracy CSV** — the participant accuracy summary only (`Session_ID`, `Rows`, `Correct`, `Incorrect`, `Accuracy_Percent`, timestamps), like `S1_accuracy.csv`.
- Use **Manual Accuracy Labels** on the dashboard to mark the actual state against the current prediction; those labels feed `Actual_State` / `Correct` in the log and the accuracy summary.
- Each log row stores:
  - `Timestamp`, `Mode`, `Event`, `Intervention_Type`, `Reward_Score`, `Time_to_Reengage`
  - `Participant_ID`, `Predicted_State`, `Actual_State`, `Correct`
- Experimental metrics also include:
  - **Time-to-re-engagement** (How quickly you looked at the hint).
  - **Off-task duration** (Time spent with no face detected/drift).
  - **Help-seeking frequency** (Number of triggered interventions).
- Includes a toggleable `baseline_mode` to compare standard un-scaffolded performance against active scaffolding metrics.
