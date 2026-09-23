import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import math
import random
import csv
import os
from datetime import datetime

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
        
        self.baseline_mode = baseline_mode
        self.doubt_start_time = None
        self.DOUBT_TRIGGER_THRESHOLD = 3.0
        
        self.intervention_active = False
        self.current_intervention = None
        self.intervention_start_time = None
        
        self.bandit_engine = ContextualBandit(arms=["Hint: Decompose Task", "Hint: Conceptual Link", "Hint: Take a Breath"])
        self.hint_disregard_count = 0
        
        self.session_log_file = "experimental_validation_log.csv"
        self._init_logger()
        self.metrics = {"time_to_reengagement": [], "off_task_duration": 0.0, "help_seeking_freq": 0}
        self.off_task_start = None

        # Frontend data bridge
        self.latest_data = {}

    def reset_calibration(self):
        self.state = "CALIBRATION"
        self.cognitive_state = "Neutral"
        self.calibration_frames = 0
        self.baseline_data = {'ear': [], 'brow': [], 'lip_dep': [], 'chin_raise': [], 'gaze_x': [], 'gaze_y': []}
        self.raw_history = {k: deque(maxlen=self.smooth_window) for k in self.raw_history}
        self.history = {k: deque(maxlen=self.history_length) for k in self.history}
        self.intervention_active = False
        self.doubt_start_time = None
        self._log_event("Calibration Reset by User")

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

    def _init_logger(self):
        if not os.path.exists(self.session_log_file):
            with open(self.session_log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Mode", "Event", "Intervention_Type", "Reward_Score", "Time_to_Reengage", "Notes"])

    def _log_event(self, event, intervention_type="N/A", reward="", time_to_reengage="", notes=""):
        mode = "Baseline" if self.baseline_mode else "Active Scaffolding"
        with open(self.session_log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode, event, intervention_type, reward, time_to_reengage, notes])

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
            if self.off_task_start is None:
                self.off_task_start = time.time()
            self.latest_data = {"state": "No Face Detected", "intervention": None, "progress": 0}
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
        
        self.latest_data = {"state": f"Calibrating: {progress}%", "intervention": None, "progress": progress}
        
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

        cv2.putText(frame, f"State: {self.cognitive_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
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
                self._log_event("Intervention Engaged", self.current_intervention, reward, time_to_reengage, "User looked at hint")
                self.intervention_active = False
                self.hint_disregard_count = 0 
                
            elif intervention_duration > 10.0: 
                self.hint_disregard_count += 1
                self.bandit_engine.update(self.current_intervention, -5.0)
                self._log_event("Intervention Ignored", self.current_intervention, -5.0, "", f"Disregard count: {self.hint_disregard_count}")
                if self.hint_disregard_count >= 2:
                    self.bandit_engine.epsilon = 1.0 
                self.intervention_active = False

        self.latest_data = {
            "state": self.cognitive_state,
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
            }
        }
