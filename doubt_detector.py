import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import math
import random
import csv
import os
import threading
import threading
from datetime import datetime


class AccuracyTracker:
    """Tracks prediction accuracy by comparing system predictions against
    user-confirmed ground-truth labels.

    Each prediction is recorded with a unique ID and timestamp. Users can
    confirm (correct) or correct (provide true label) via the dashboard.
    The tracker then computes overall and per-state accuracy percentages.
    """

    VALID_STATES = ("Neutral", "Productive Struggle", "Unresolved Doubt",
                    "Drift / Droop (Off-task)")
    FEATURE_NAMES = ("ear", "brow", "lip_dep", "chin_raise", "gaze_x", "gaze_y")
    CSV_FIELDS = ("id", "timestamp", "predicted", "actual", "is_correct",
                  *FEATURE_NAMES)

    def __init__(self, max_history=500, storage_file="accuracy_feedback.csv"):
        self.max_history = max_history
        self.storage_file = storage_file
        self._lock = threading.RLock()
        self.predictions = deque(maxlen=max_history)
        self._next_id = 1
        self._load()

    # ---- Recording ----

    def record_prediction(self, predicted_state, features=None):
        """Record a new system prediction. Called once per cognitive-state change."""
        if predicted_state not in self.VALID_STATES:
            raise ValueError(f"Invalid predicted state: {predicted_state}")
        with self._lock:
            record = {
                "id": self._next_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "predicted": predicted_state,
                "actual": None,
                "is_correct": None,
                "features": {
                    name: float(features[name])
                    for name in self.FEATURE_NAMES
                    if features is not None and name in features
                },
            }
            self._next_id += 1
            self.predictions.append(record)
            self._save()
            return record["id"]

    # ---- User Feedback ----

    def confirm_prediction(self, prediction_id):
        """User confirms the system's prediction was correct."""
        with self._lock:
            rec = self._find(prediction_id)
            if rec is None:
                return False
            rec["actual"] = rec["predicted"]
            rec["is_correct"] = True
            self._save()
            return True

    def correct_prediction(self, prediction_id, actual_state):
        """User provides the true label (prediction was wrong)."""
        if actual_state not in self.VALID_STATES:
            return False
        with self._lock:
            rec = self._find(prediction_id)
            if rec is None:
                return False
            rec["actual"] = actual_state
            rec["is_correct"] = (actual_state == rec["predicted"])
            self._save()
            return True

    def discard_unverified(self, prediction_id):
        """Remove a prompt sample that was skipped or expired."""
        with self._lock:
            record = self._find(prediction_id)
            if record is None or record["is_correct"] is not None:
                return False
            self.predictions = deque(
                (item for item in self.predictions if item["id"] != prediction_id),
                maxlen=self.max_history,
            )
            self._save()
            return True

    # ---- Accuracy Calculation ----

    def get_accuracy(self):
        """Return overall and per-state accuracy stats."""
        with self._lock:
            predictions = list(self.predictions)
        verified = [r for r in predictions if r["is_correct"] is not None]
        total = len(verified)
        correct = sum(1 for r in verified if r["is_correct"])

        overall_pct = round((correct / total) * 100, 1) if total > 0 else 0.0

        # Per-state breakdown
        per_state = {}
        for state in self.VALID_STATES:
            state_records = [r for r in verified if r["predicted"] == state]
            state_total = len(state_records)
            state_correct = sum(1 for r in state_records if r["is_correct"])
            per_state[state] = {
                "total": state_total,
                "correct": state_correct,
                "accuracy_pct": round((state_correct / state_total) * 100, 1) if state_total > 0 else None,
            }

        return {
            "overall_accuracy_pct": overall_pct,
            "total_verified": total,
            "total_correct": correct,
            "total_predictions": len(predictions),
            "per_state": per_state,
        }

    def get_recent_predictions(self, n=10):
        """Return the *n* most recent prediction records (newest first)."""
        with self._lock:
            records = list(reversed(self.predictions))[:n]
            return [{key: value for key, value in record.items() if key != "features"}
                    for record in records]

    # ---- Internal ----

    def _find(self, prediction_id):
        for rec in self.predictions:
            if rec["id"] == prediction_id:
                return rec
        return None

    def _load(self):
        if not os.path.exists(self.storage_file):
            self._save()
            return
        with open(self.storage_file, "r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                is_correct = row.get("is_correct", "")
                self.predictions.append({
                    "id": int(row["id"]),
                    "timestamp": row["timestamp"],
                    "predicted": row["predicted"],
                    "actual": row.get("actual") or None,
                    "is_correct": (
                        None if not is_correct else is_correct.lower() == "true"
                    ),
                    "features": {
                        name: float(row[name])
                        for name in self.FEATURE_NAMES
                        if row.get(name)
                    },
                })
                self._next_id = max(self._next_id, int(row["id"]) + 1)

    def _save(self):
        temporary_file = self.storage_file + ".tmp"
        with open(temporary_file, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.CSV_FIELDS)
            writer.writeheader()
            for record in self.predictions:
                row = {
                    "id": record["id"],
                    "timestamp": record["timestamp"],
                    "predicted": record["predicted"],
                    "actual": record["actual"] or "",
                    "is_correct": (
                        "" if record["is_correct"] is None
                        else record["is_correct"]
                    ),
                }
                row.update(record["features"])
                writer.writerow(row)
        os.replace(temporary_file, self.storage_file)


class ContextualBandit:
    def __init__(self, arms, epsilon=0.2):
        self.arms = arms
        self.epsilon = epsilon
        self.q_values = {arm: 0.0 for arm in arms}
        self.action_counts = {arm: 0 for arm in arms}

    def select_arm(self):
        if random.random() < self.epsilon:
            return random.choice(self.arms)
        else:
            max_q = max(self.q_values.values())
            best_arms = [arm for arm, q in self.q_values.items() if q == max_q]
            return random.choice(best_arms)

    def update(self, arm, reward):
        self.action_counts[arm] += 1
        n = self.action_counts[arm]
        value = self.q_values[arm]
        self.q_values[arm] = value + (1.0 / n) * (reward - value)

class DoubtDetectionSystem:
    SELF_REPORT_INTERVAL_SECONDS = 30
    SELF_REPORT_TIMEOUT_SECONDS = 15
    # Automatic timed prompts are disabled; accuracy is measured via manual labels.
    AUTO_SELF_REPORT_ENABLED = False

    def __init__(self, baseline_mode=False):
        import urllib.request
        self.model_path = 'face_landmarker.task'
        if not os.path.exists(self.model_path):
            print("Downloading face_landmarker.task model...")
            url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
            urllib.request.urlretrieve(url, self.model_path)
            
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1)
            
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.mp_image = mp.Image
        self.image_format = mp.ImageFormat.SRGB
        
        self.state = "CALIBRATION" 
        self.cognitive_state = "Neutral"
        self.calibration_frames = 0
        self.CALIBRATION_DURATION = 150 # 5 seconds
        
        self.baseline_data = {'ear': [], 'brow': [], 'lip_dep': [], 'chin_raise': [], 'gaze_x': [], 'gaze_y': []}
        self.thresholds = {}
        self.history_length = 30 
        
        # Adding smoothing queues to reduce jitter (Accuracy Fix)
        self.smooth_window = 5
        self.raw_history = {
            'ear': deque(maxlen=self.smooth_window),
            'brow': deque(maxlen=self.smooth_window),
            'lip_dep': deque(maxlen=self.smooth_window),
            'chin_raise': deque(maxlen=self.smooth_window)
        }
        
        self.history = {
            'ear': deque(maxlen=self.history_length),
            'brow': deque(maxlen=self.history_length),
            'gaze_x': deque(maxlen=self.history_length),
            'gaze_y': deque(maxlen=self.history_length),
        }
        self.stability_window = 30
        self.state_history = deque(maxlen=self.stability_window)
        
        self.baseline_mode = baseline_mode
        self.doubt_start_time = None
        self.DOUBT_TRIGGER_THRESHOLD = 3.0
        
        self.intervention_active = False
        self.current_intervention = None
        self.intervention_start_time = None
        
        self.bandit_engine = ContextualBandit(arms=["Hint: Decompose Task", "Hint: Conceptual Link", "Hint: Take a Breath"])
        self.hint_disregard_count = 0

        # Matches results_datasets / research-paper validation CSV schema
        self.SESSION_LOG_FIELDS = [
            "Timestamp",
            "Mode",
            "Event",
            "Intervention_Type",
            "Reward_Score",
            "Time_to_Reengage",
            "Participant_ID",
            "Predicted_State",
            "Actual_State",
            "Correct",
        ]
        self.participant_id = "S1"
        self.session_log_file = "experimental_validation_log.csv"
        self._reference_actual_state = None
        self._init_logger()
        self.metrics = {"time_to_reengagement": [], "off_task_duration": 0.0, "help_seeking_freq": 0}
        self.off_task_start = None

        # Frontend data bridge
        self.latest_data = {}

        # Accuracy tracking – records predictions on state changes
        self.accuracy_tracker = AccuracyTracker()
        self._prev_cognitive_state = None
        self.self_report_tracker = AccuracyTracker(
            storage_file="self_report_labels.csv"
        )
        self._self_report_lock = threading.Lock()
        self._self_report_prompt_id = None
        self._self_report_prompt_started = None
        self._next_self_report_at = None

    def reset_calibration(self):
        self.state = "CALIBRATION"
        self.cognitive_state = "Neutral"
        self.calibration_frames = 0
        self.baseline_data = {'ear': [], 'brow': [], 'lip_dep': [], 'chin_raise': [], 'gaze_x': [], 'gaze_y': []}
        self.raw_history = {k: deque(maxlen=self.smooth_window) for k in self.raw_history}
        self.history = {k: deque(maxlen=self.history_length) for k in self.history}
        self.state_history.clear()
        with self._self_report_lock:
            self._discard_self_report_prompt()
            self._next_self_report_at = None
        self.intervention_active = False
        self.doubt_start_time = None
        self._log_event("Calibration Reset by User")

    def _discard_self_report_prompt(self):
        if self._self_report_prompt_id is not None:
            self.self_report_tracker.discard_unverified(
                self._self_report_prompt_id
            )
        self._self_report_prompt_id = None
        self._self_report_prompt_started = None

    def _update_self_report_prompt(self, features, current_time):
        if not self.AUTO_SELF_REPORT_ENABLED:
            return None
        with self._self_report_lock:
            if self._self_report_prompt_id is not None:
                elapsed = current_time - self._self_report_prompt_started
                if elapsed >= self.SELF_REPORT_TIMEOUT_SECONDS:
                    self._discard_self_report_prompt()
                    self._next_self_report_at = (
                        current_time + self.SELF_REPORT_INTERVAL_SECONDS
                    )

            if (
                self._self_report_prompt_id is None
                and self._next_self_report_at is not None
                and current_time >= self._next_self_report_at
                and self.cognitive_state in self.self_report_tracker.VALID_STATES
            ):
                self._self_report_prompt_id = (
                    self.self_report_tracker.record_prediction(
                        self.cognitive_state, features
                    )
                )
                self._self_report_prompt_started = current_time

            prompt = None
            if self._self_report_prompt_id is not None:
                elapsed = current_time - self._self_report_prompt_started
                prompt = {
                    "id": self._self_report_prompt_id,
                    "seconds_remaining": max(
                        0,
                        int(self.SELF_REPORT_TIMEOUT_SECONDS - elapsed),
                    ),
                }

            return prompt

    def record_manual_label(self, actual_state):
        """Manually label the current predicted state for session accuracy."""
        if actual_state not in AccuracyTracker.VALID_STATES:
            return None
        predicted = self.cognitive_state
        if predicted not in AccuracyTracker.VALID_STATES:
            return None

        self._reference_actual_state = actual_state
        pred_id = self.accuracy_tracker.record_prediction(predicted)
        self.accuracy_tracker.correct_prediction(pred_id, actual_state)
        self._log_event(
            "Manual State Label",
            predicted_state=predicted,
            actual_state=actual_state,
        )
        return self.get_manual_accuracy_stats()

    def get_manual_accuracy_stats(self):
        """Accuracy from manually labeled session-log rows (Correct True/False)."""
        rows = self._labeled_session_rows()
        total = len(rows)
        correct = sum(1 for row in rows if row.get("Correct") == "True")
        incorrect = total - correct
        accuracy_pct = round((correct / total) * 100, 2) if total else None
        timestamps = [row.get("Timestamp", "") for row in rows if row.get("Timestamp")]
        return {
            "participant_id": self.participant_id,
            "rows": total,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy_pct": accuracy_pct,
            "start_timestamp": timestamps[0] if timestamps else "",
            "end_timestamp": timestamps[-1] if timestamps else "",
            "predicted_state": (
                self.cognitive_state
                if self.cognitive_state in AccuracyTracker.VALID_STATES
                else None
            ),
        }

    def _labeled_session_rows(self):
        if not os.path.exists(self.session_log_file):
            return []
        try:
            with open(self.session_log_file, "r", newline="", encoding="utf-8") as file:
                return [
                    row
                    for row in csv.DictReader(file)
                    if row.get("Correct") in ("True", "False")
                ]
        except (OSError, csv.Error):
            return []

    def write_accuracy_csv(self, output_path=None):
        """Write a one-row accuracy summary CSV (S1–S25 summary schema)."""
        stats = self.get_manual_accuracy_stats()
        if output_path is None:
            output_path = f"{self.participant_id}_accuracy.csv"
        fieldnames = [
            "Session_ID",
            "Rows",
            "Correct",
            "Incorrect",
            "Accuracy_Percent",
            "Start_Timestamp",
            "End_Timestamp",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow({
                "Session_ID": stats["participant_id"],
                "Rows": stats["rows"],
                "Correct": stats["correct"],
                "Incorrect": stats["incorrect"],
                "Accuracy_Percent": (
                    "" if stats["accuracy_pct"] is None else stats["accuracy_pct"]
                ),
                "Start_Timestamp": stats["start_timestamp"],
                "End_Timestamp": stats["end_timestamp"],
            })
        return output_path, stats

    def submit_self_report(self, prediction_id, actual_state):
        if actual_state is not None and actual_state not in self.self_report_tracker.VALID_STATES:
            return "invalid_state"
        with self._self_report_lock:
            if prediction_id != self._self_report_prompt_id:
                return "not_found"
            if actual_state is None:
                self._discard_self_report_prompt()
                self._next_self_report_at = (
                    time.monotonic() + self.SELF_REPORT_INTERVAL_SECONDS
                )
                return "skipped"
            if not self.self_report_tracker.correct_prediction(
                prediction_id, actual_state
            ):
                return "not_found"
            # Used as Actual_State / Correct on subsequent session-log rows
            self._reference_actual_state = actual_state
            self._self_report_prompt_id = None
            self._self_report_prompt_started = None
            self._next_self_report_at = (
                time.monotonic() + self.SELF_REPORT_INTERVAL_SECONDS
            )
            return "labeled"

    def get_self_report_data(self, current_time=None):
        if current_time is None:
            current_time = time.monotonic()
        with self._self_report_lock:
            prompt = None
            if self._self_report_prompt_id is not None:
                elapsed = current_time - self._self_report_prompt_started
                prompt = {
                    "id": self._self_report_prompt_id,
                    "seconds_remaining": max(
                        0,
                        int(self.SELF_REPORT_TIMEOUT_SECONDS - elapsed),
                    ),
                }
        return {
            "prompt": prompt,
            "accuracy": self.self_report_tracker.get_accuracy(),
        }

    def toggle_mode(self):
        self.baseline_mode = not self.baseline_mode
        self._log_event(f"Mode toggled to {'Baseline' if self.baseline_mode else 'Active Scaffolding'}")
        return self.baseline_mode

    def force_intervention(self):
        self.intervention_active = True
        self.intervention_start_time = time.time()
        self.current_intervention = self.bandit_engine.select_arm()
        self.doubt_start_time = None
        self.metrics['help_seeking_freq'] += 1
        self._log_event("Forced Intervention Triggered", self.current_intervention)

    def set_participant_id(self, participant_id):
        """Set the participant/session ID written into downloaded CSV rows."""
        cleaned = str(participant_id or "").strip()
        if not cleaned:
            return False
        self.participant_id = cleaned
        return True

    def _session_log_headers_ok(self):
        if not os.path.exists(self.session_log_file):
            return False
        try:
            with open(self.session_log_file, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
            return header == self.SESSION_LOG_FIELDS
        except (OSError, csv.Error, StopIteration):
            return False

    def _init_logger(self):
        if self._session_log_headers_ok():
            return
        if os.path.exists(self.session_log_file):
            backup = f"{self.session_log_file}.bak"
            try:
                os.replace(self.session_log_file, backup)
            except OSError:
                pass
        with open(self.session_log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.SESSION_LOG_FIELDS)
            writer.writeheader()

    def _log_event(
        self,
        event,
        intervention_type="",
        reward="",
        time_to_reengage="",
        predicted_state=None,
        actual_state=None,
    ):
        mode = "Baseline" if self.baseline_mode else "Active Scaffolding"
        predicted = predicted_state if predicted_state is not None else self.cognitive_state
        if predicted not in AccuracyTracker.VALID_STATES:
            predicted = "Neutral"

        actual = actual_state if actual_state is not None else self._reference_actual_state
        if actual is not None and actual not in AccuracyTracker.VALID_STATES:
            actual = None

        if actual is None:
            correct = ""
            actual_value = ""
        else:
            actual_value = actual
            correct = "True" if predicted == actual else "False"

        reward_value = "" if reward == "" or reward is None else reward
        ttr_value = "" if time_to_reengage == "" or time_to_reengage is None else time_to_reengage
        intervention_value = "" if not intervention_type or intervention_type == "N/A" else intervention_type

        with open(self.session_log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.SESSION_LOG_FIELDS)
            writer.writerow({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Mode": mode,
                "Event": event,
                "Intervention_Type": intervention_value,
                "Reward_Score": reward_value,
                "Time_to_Reengage": ttr_value,
                "Participant_ID": self.participant_id,
                "Predicted_State": predicted,
                "Actual_State": actual_value,
                "Correct": correct,
            })

    def _euclidean_distance(self, p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def extract_features(self, landmarks):
        # ACCURACY FIX: Normalize by Face Width (Outer eye corners 33 and 263)
        # This makes features scale-invariant (doesn't matter if you lean in or out)
        face_width = self._euclidean_distance(landmarks[33], landmarks[263])
        if face_width == 0: face_width = 1.0 # prevent div by zero
        
        # 1. EAR (Eye Aspect Ratio is inherently scale-invariant, but we'll keep the standard formula)
        left_v1 = self._euclidean_distance(landmarks[159], landmarks[145])
        left_v2 = self._euclidean_distance(landmarks[158], landmarks[153])
        left_h = self._euclidean_distance(landmarks[33], landmarks[133])
        left_ear = (left_v1 + left_v2) / (2.0 * left_h) if left_h > 0 else 0
        
        right_v1 = self._euclidean_distance(landmarks[386], landmarks[374])
        right_v2 = self._euclidean_distance(landmarks[385], landmarks[380])
        right_h = self._euclidean_distance(landmarks[362], landmarks[263])
        right_ear = (right_v1 + right_v2) / (2.0 * right_h) if right_h > 0 else 0
        
        raw_ear = (left_ear + right_ear) / 2.0
        
        # 2. Brow Height (Normalized)
        left_brow = self._euclidean_distance(landmarks[107], landmarks[8])
        right_brow = self._euclidean_distance(landmarks[336], landmarks[8])
        raw_brow_height = ((left_brow + right_brow) / 2.0) / face_width
        
        # 3. Lip Corner Depression (Normalized)
        lip_left = landmarks[61].y - landmarks[17].y 
        lip_right = landmarks[291].y - landmarks[17].y
        raw_lip_dep = ((lip_left + lip_right) / 2.0) # y-coords are inherently normalized [0,1] in MediaPipe
        
        # 4. Chin Raiser (Normalized)
        raw_chin_raise = self._euclidean_distance(landmarks[152], landmarks[17]) / face_width
        
        # Smoothing (Exponential Moving Average / Median)
        self.raw_history['ear'].append(raw_ear)
        self.raw_history['brow'].append(raw_brow_height)
        self.raw_history['lip_dep'].append(raw_lip_dep)
        self.raw_history['chin_raise'].append(raw_chin_raise)
        
        ear = np.median(self.raw_history['ear'])
        brow_height = np.median(self.raw_history['brow'])
        lip_dep = np.median(self.raw_history['lip_dep'])
        chin_raise = np.median(self.raw_history['chin_raise'])

        # Gaze
        left_iris = landmarks[468]
        right_iris = landmarks[473]
        left_gaze_x = (left_iris.x - landmarks[33].x) / left_h if left_h > 0 else 0
        left_gaze_y = (left_iris.y - landmarks[159].y) / left_v1 if left_v1 > 0 else 0
        right_gaze_x = (right_iris.x - landmarks[362].x) / right_h if right_h > 0 else 0
        right_gaze_y = (right_iris.y - landmarks[386].y) / right_v1 if right_v1 > 0 else 0
        gaze_x = (left_gaze_x + right_gaze_x) / 2.0
        gaze_y = (left_gaze_y + right_gaze_y) / 2.0
        
        return {'ear': ear, 'brow': brow_height, 'lip_dep': lip_dep, 'chin_raise': chin_raise, 'gaze_x': gaze_x, 'gaze_y': gaze_y}

    def process_frame(self, frame):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp_image(image_format=self.image_format, data=rgb_frame)
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            cv2.putText(frame, "No Face Detected", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self.state_history.clear()
            with self._self_report_lock:
                self._discard_self_report_prompt()
            if self.off_task_start is None:
                self.off_task_start = time.time()
            self.latest_data = {
                "state": "No Face Detected",
                "intervention": None,
                "progress": 0,
                "state_stability_pct": None,
                "stability_samples": 0,
                "self_report": self.get_self_report_data(),
            }
            return frame
        else:
            if self.off_task_start is not None:
                self.metrics['off_task_duration'] += time.time() - self.off_task_start
                self.off_task_start = None
            
        landmarks = detection_result.face_landmarks[0]
        features = self.extract_features(landmarks)
        
        if self.state == "CALIBRATION":
            self._run_phase1(features, frame)
        else:
            self._run_phase2_to_6(features, frame)
            
        return frame

    def _run_phase1(self, features, frame):
        self.baseline_data['ear'].append(features['ear'])
        self.baseline_data['brow'].append(features['brow'])
        self.baseline_data['lip_dep'].append(features['lip_dep'])
        self.baseline_data['chin_raise'].append(features['chin_raise'])
        self.baseline_data['gaze_x'].append(features['gaze_x'])
        self.baseline_data['gaze_y'].append(features['gaze_y'])
        self.calibration_frames += 1
        
        progress = int((self.calibration_frames / self.CALIBRATION_DURATION) * 100)
        cv2.putText(frame, f"Phase 1 Calibration: {progress}%", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        self.latest_data = {
            "state": f"Calibrating: {progress}%",
            "intervention": None,
            "progress": progress,
            "state_stability_pct": None,
            "stability_samples": 0,
            "self_report": self.get_self_report_data(),
        }
        
        if self.calibration_frames >= self.CALIBRATION_DURATION:
            self.thresholds['ear_mean'] = np.mean(self.baseline_data['ear'])
            self.thresholds['ear_std'] = np.std(self.baseline_data['ear'])
            self.thresholds['brow_mean'] = np.mean(self.baseline_data['brow'])
            self.thresholds['brow_std'] = np.std(self.baseline_data['brow'])
            self.thresholds['lip_mean'] = np.mean(self.baseline_data['lip_dep'])
            self.thresholds['lip_std'] = np.std(self.baseline_data['lip_dep'])
            self.thresholds['chin_mean'] = np.mean(self.baseline_data['chin_raise'])
            self.thresholds['chin_std'] = np.std(self.baseline_data['chin_raise'])
            
            # Adjusted multipliers for scale-invariant normalized distances
            self.thresholds['theta_brow'] = self.thresholds['brow_mean'] - (1.0 * self.thresholds['brow_std'])
            self.thresholds['theta_lid_tight'] = self.thresholds['ear_mean'] - (1.0 * self.thresholds['ear_std'])
            self.thresholds['theta_lid_droop'] = self.thresholds['ear_mean'] - (2.5 * self.thresholds['ear_std'])
            self.thresholds['theta_lip_dep'] = self.thresholds['lip_mean'] + (1.5 * self.thresholds['lip_std'])
            self.thresholds['theta_chin_raise'] = self.thresholds['chin_mean'] - (1.5 * self.thresholds['chin_std'])
            
            self.thresholds['gaze_var_baseline'] = np.var(self.baseline_data['gaze_x']) + np.var(self.baseline_data['gaze_y'])
            self.thresholds['gaze_x_mean'] = np.mean(self.baseline_data['gaze_x'])
            self.thresholds['gaze_y_mean'] = np.mean(self.baseline_data['gaze_y'])
            
            self.state = "MONITORING"
            self._next_self_report_at = (
                time.monotonic() + self.SELF_REPORT_INTERVAL_SECONDS
            )
            self._log_event("Calibration Completed")

    def _run_phase2_to_6(self, features, frame):
        self.history['ear'].append(features['ear'])
        self.history['brow'].append(features['brow'])
        self.history['gaze_x'].append(features['gaze_x'])
        self.history['gaze_y'].append(features['gaze_y'])
        
        au4_active = features['brow'] < self.thresholds['theta_brow']
        au7_active = features['ear'] < self.thresholds['theta_lid_tight'] and features['ear'] > self.thresholds['theta_lid_droop']
        au15_active = features['lip_dep'] > self.thresholds['theta_lip_dep']
        au17_active = features['chin_raise'] < self.thresholds['theta_chin_raise']
        au43_active = features['ear'] < self.thresholds['theta_lid_droop']
        
        if len(self.history['gaze_x']) == self.history_length:
            total_gaze_var = np.var(self.history['gaze_x']) + np.var(self.history['gaze_y'])
            active_saccades = total_gaze_var > (self.thresholds['gaze_var_baseline'] * 1.5)
            
            if au4_active and active_saccades:
                self.cognitive_state = "Productive Struggle"
                color = (0, 255, 0)
            elif au4_active and not active_saccades:
                self.cognitive_state = "Unresolved Doubt"
                color = (0, 0, 255)
            elif au43_active or total_gaze_var > (self.thresholds['gaze_var_baseline'] * 4.0):
                self.cognitive_state = "Drift / Droop (Off-task)"
                color = (0, 165, 255)
            else:
                self.cognitive_state = "Neutral"
                color = (255, 255, 255)
        else:
            self.cognitive_state = "Buffering..."
            color = (200, 200, 200)

        if self.cognitive_state != "Buffering...":
            self.state_history.append(self.cognitive_state)
        state_stability_pct = None
        if len(self.state_history) == self.stability_window:
            matching_frames = sum(
                state == self.cognitive_state for state in self.state_history
            )
            state_stability_pct = round(
                matching_frames / self.stability_window * 100, 1
            )
        self._update_self_report_prompt(features, time.monotonic())

        cv2.putText(frame, f"State: {self.cognitive_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Record prediction only on state transitions (not every frame)
        if self.cognitive_state != self._prev_cognitive_state:
            if self.cognitive_state != "Buffering...":
                self.accuracy_tracker.record_prediction(self.cognitive_state, features)
            self._prev_cognitive_state = self.cognitive_state

        current_time = time.time()
        
        if self.cognitive_state == "Unresolved Doubt":
            if self.doubt_start_time is None: self.doubt_start_time = current_time
        else:
            self.doubt_start_time = None
            
        if not self.baseline_mode and not self.intervention_active and self.doubt_start_time is not None:
            if (current_time - self.doubt_start_time) > self.DOUBT_TRIGGER_THRESHOLD:
                self.intervention_active = True
                self.intervention_start_time = current_time
                self.current_intervention = self.bandit_engine.select_arm()
                self.doubt_start_time = None
                self.metrics['help_seeking_freq'] += 1
                self._log_event("Intervention Triggered", self.current_intervention)
                
        if self.intervention_active:
            # Draw on frame (useful if looking directly at feed)
            cv2.rectangle(frame, (400, 350), (620, 450), (255, 200, 100), -1)
            cv2.putText(frame, "SYSTEM HINT:", (410, 375), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(frame, self.current_intervention, (410, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            gaze_shifted_x = abs(features['gaze_x'] - self.thresholds['gaze_x_mean']) > 0.05
            gaze_shifted_y = abs(features['gaze_y'] - self.thresholds['gaze_y_mean']) > 0.05
            intervention_duration = current_time - self.intervention_start_time
            
            if gaze_shifted_x or gaze_shifted_y:
                time_to_reengage = round(intervention_duration, 2)
                self.metrics['time_to_reengagement'].append(time_to_reengage)
                reward = max(0, 10.0 - time_to_reengage)
                self.bandit_engine.update(self.current_intervention, reward)
                self._log_event(
                    "Intervention Engaged",
                    self.current_intervention,
                    reward,
                    time_to_reengage,
                )
                self.intervention_active = False
                self.hint_disregard_count = 0 
                
            elif intervention_duration > 10.0: 
                self.hint_disregard_count += 1
                self.bandit_engine.update(self.current_intervention, -5.0)
                self._log_event(
                    "Intervention Ignored",
                    self.current_intervention,
                    -5.0,
                )
                if self.hint_disregard_count >= 2:
                    self.bandit_engine.epsilon = 1.0 
                self.intervention_active = False

        self.latest_data = {
            "state": self.cognitive_state,
            "state_stability_pct": state_stability_pct,
            "stability_samples": len(self.state_history),
            "self_report": self.get_self_report_data(),
            "manual_accuracy": self.get_manual_accuracy_stats(),
            "participant_id": self.participant_id,
            "mode": "Baseline (Logging)" if self.baseline_mode else "Active Scaffolding",
            "intervention": self.current_intervention if self.intervention_active else None,
            "metrics": {
                "avg_reengage": round(float(np.mean(self.metrics['time_to_reengagement'])), 1) if self.metrics['time_to_reengagement'] else 0,
                "off_task": round(self.metrics['off_task_duration'], 1),
                "help_seeking_freq": self.metrics['help_seeking_freq'],
                "bandit_epsilon": round(self.bandit_engine.epsilon, 2),
                "au4_active": bool(au4_active),
                "au7_active": bool(au7_active),
                "au15_active": bool(au15_active),
                "au17_active": bool(au17_active)
            },
            "accuracy": self.accuracy_tracker.get_accuracy(),
            "recent_predictions": self.accuracy_tracker.get_recent_predictions(5),
        }
