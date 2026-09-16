# Optical Doubt-Detection and Pre-Emptive Cognitive Scaffolding System
## Implementation: Phases 1 to 3

This repository contains the full implementation of the first three phases of the Optical Doubt-Detection system as specified in the development plan.

### Requirements

Install the dependencies using pip:
```bash
pip install -r requirements.txt
```

### Running the System

Execute the main script:
```bash
python doubt_detector.py
```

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
- The system automatically compiles a CSV log (`experimental_validation_log.csv`) every session.
- Logs timestamps, intervention types, bandit rewards, and measures:
  - **Time-to-re-engagement** (How quickly you looked at the hint).
  - **Off-task duration** (Time spent with no face detected/drift).
  - **Help-seeking frequency** (Number of triggered interventions).
- Includes a toggleable `baseline_mode` to compare standard un-scaffolded performance against active scaffolding metrics.
