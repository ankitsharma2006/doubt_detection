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
        # Epsilon-greedy selection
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
        # Mediapipe Tasks API Setup
        import urllib.request
        model_path = 'face_landmarker.task'
        if not os.path.exists(model_path):
            print("Downloading face_landmarker.task model...")
            url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
            urllib.request.urlretrieve(url, model_path)
            
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1)
            
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.mp_image = mp.Image
        self.image_format = mp.ImageFormat.SRGB
        
        # System states
        self.state = "CALIBRATION" 
        self.cognitive_state = "Neutral"
        self.calibration_frames = 0
        self.CALIBRATION_DURATION = 150 # ~5 seconds at 30fps
        
        # History and Thresholds (Phases 1-3)
        self.baseline_data = {'ear': [], 'brow': [], 'gaze_x': [], 'gaze_y': []}
        self.thresholds = {}
        self.history_length = 30 
        self.history = {
            'ear': deque(maxlen=self.history_length),
            'brow': deque(maxlen=self.history_length),
            'gaze_x': deque(maxlen=self.history_length),
            'gaze_y': deque(maxlen=self.history_length),
            'saccade_var': deque(maxlen=self.history_length)
        }
        
        # Phase 4 & 5: Intervention and Bandit System
        self.baseline_mode = baseline_mode # If True, don't intervene, just log (Phase 6)
        self.doubt_start_time = None
        self.DOUBT_TRIGGER_THRESHOLD = 3.0 # seconds of sustained doubt before intervention (shortened for testing)
        
        self.intervention_active = False
        self.current_intervention = None
        self.intervention_start_time = None
        self.intervention_prompt_box = (400, 350, 620, 450) # x1, y1, x2, y2 of the hint box
        
        self.bandit_engine = ContextualBandit(arms=["Hint: Decompose Task", "Hint: Conceptual Link", "Hint: Take a Breath"])
        self.hint_disregard_count = 0
        
        # Phase 6: Experimental Logging
        self.session_log_file = "experimental_validation_log.csv"
        self._init_logger()
        self.metrics = {
            "time_to_reengagement": [],
            "off_task_duration": 0.0,
            "help_seeking_freq": 0
        }
        self.off_task_start = None

    def _init_logger(self):
        if not os.path.exists(self.session_log_file):
            with open(self.session_log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Mode", "Event", "Intervention_Type", "Reward_Score", "Time_to_Reengage", "Notes"])

    def _log_event(self, event, intervention_type="N/A", reward="", time_to_reengage="", notes=""):
        mode = "Baseline (No Intervention)" if self.baseline_mode else "Active Scaffolding"
        with open(self.session_log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mode, event, intervention_type, reward, time_to_reengage, notes])

    def _euclidean_distance(self, p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def extract_features(self, landmarks):
        # 1. EAR
        left_v1 = self._euclidean_distance(landmarks[159], landmarks[145])
        left_v2 = self._euclidean_distance(landmarks[158], landmarks[153])
        left_h = self._euclidean_distance(landmarks[33], landmarks[133])
        left_ear = (left_v1 + left_v2) / (2.0 * left_h)
        
        right_v1 = self._euclidean_distance(landmarks[386], landmarks[374])
        right_v2 = self._euclidean_distance(landmarks[385], landmarks[380])
        right_h = self._euclidean_distance(landmarks[362], landmarks[263])
        right_ear = (right_v1 + right_v2) / (2.0 * right_h)
        
        ear = (left_ear + right_ear) / 2.0
        
        # 2. Brow
        left_brow = self._euclidean_distance(landmarks[107], landmarks[8])
        right_brow = self._euclidean_distance(landmarks[336], landmarks[8])
        brow_height = (left_brow + right_brow) / 2.0
        
        # 3. Gaze
        left_iris = landmarks[468]
        right_iris = landmarks[473]
        
        left_gaze_x = (left_iris.x - landmarks[33].x) / left_h
        left_gaze_y = (left_iris.y - landmarks[159].y) / left_v1
        
        right_gaze_x = (right_iris.x - landmarks[362].x) / right_h
        right_gaze_y = (right_iris.y - landmarks[386].y) / right_v1
        
        gaze_x = (left_gaze_x + right_gaze_x) / 2.0
        gaze_y = (left_gaze_y + right_gaze_y) / 2.0
        
        return {'ear': ear, 'brow': brow_height, 'gaze_x': gaze_x, 'gaze_y': gaze_y}

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp_image(image_format=self.image_format, data=rgb_frame)
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            cv2.putText(frame, "No Face Detected", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if self.off_task_start is None:
                self.off_task_start = time.time()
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
        self.baseline_data['gaze_x'].append(features['gaze_x'])
        self.baseline_data['gaze_y'].append(features['gaze_y'])
        self.calibration_frames += 1
        
        progress = int((self.calibration_frames / self.CALIBRATION_DURATION) * 100)
        cv2.putText(frame, f"Phase 1 Calibration: {progress}%", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        if self.calibration_frames >= self.CALIBRATION_DURATION:
            self.thresholds['ear_mean'] = np.mean(self.baseline_data['ear'])
            self.thresholds['ear_std'] = np.std(self.baseline_data['ear'])
            self.thresholds['brow_mean'] = np.mean(self.baseline_data['brow'])
            self.thresholds['brow_std'] = np.std(self.baseline_data['brow'])
            
            self.thresholds['theta_brow'] = self.thresholds['brow_mean'] - (1.0 * self.thresholds['brow_std'])
            self.thresholds['theta_lid_droop'] = self.thresholds['ear_mean'] - (2.5 * self.thresholds['ear_std'])
            self.thresholds['gaze_var_baseline'] = np.var(self.baseline_data['gaze_x']) + np.var(self.baseline_data['gaze_y'])
            
            # Gaze bounding threshold for Habituation check (looking bottom right)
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
        au43_active = features['ear'] < self.thresholds['theta_lid_droop']
        
        # Phase 3 Disambiguation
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
        
        # ==========================================
        # Phase 4 & 5: Pre-Emptive Scaffolding & Adaptive Loop
        # ==========================================
        current_time = time.time()
        
        # 1. Doubt Timer tracking
        if self.cognitive_state == "Unresolved Doubt":
            if self.doubt_start_time is None:
                self.doubt_start_time = current_time
        else:
            self.doubt_start_time = None
            
        # 2. Trigger Intervention if doubt is sustained
        if not self.baseline_mode and not self.intervention_active and self.doubt_start_time is not None:
            if (current_time - self.doubt_start_time) > self.DOUBT_TRIGGER_THRESHOLD:
                # Trigger Pre-Emptive Scaffolding
                self.intervention_active = True
                self.intervention_start_time = current_time
                self.current_intervention = self.bandit_engine.select_arm()
                self.doubt_start_time = None
                self.metrics['help_seeking_freq'] += 1
                self._log_event("Intervention Triggered", self.current_intervention)
                
        # 3. Handle Active Intervention and Gaze-Gated Habituation
        if self.intervention_active:
            # Draw Intervention Box
            x1, y1, x2, y2 = self.intervention_prompt_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 100), -1)
            cv2.putText(frame, "SYSTEM HINT:", (x1+10, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(frame, self.current_intervention, (x1+10, y1+55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Gaze-Gated Habituation (Check if user is looking at the hint)
            # Simplistic proxy: Gaze shifts significantly relative to mean
            gaze_shifted_x = abs(features['gaze_x'] - self.thresholds['gaze_x_mean']) > 0.05
            gaze_shifted_y = abs(features['gaze_y'] - self.thresholds['gaze_y_mean']) > 0.05
            
            intervention_duration = current_time - self.intervention_start_time
            
            if gaze_shifted_x or gaze_shifted_y:
                # User engaged with the hint
                time_to_reengage = round(intervention_duration, 2)
                self.metrics['time_to_reengagement'].append(time_to_reengage)
                
                # Reward the bandit engine (faster re-engagement = higher reward)
                reward = max(0, 10.0 - time_to_reengage)
                self.bandit_engine.update(self.current_intervention, reward)
                
                self._log_event("Intervention Engaged", self.current_intervention, reward, time_to_reengage, "User looked at hint")
                self.intervention_active = False
                self.hint_disregard_count = 0 # Reset disregard counter
                
            elif intervention_duration > 10.0: # Ignored for 10 seconds
                self.hint_disregard_count += 1
                
                # Penalize bandit for disregarded hint
                self.bandit_engine.update(self.current_intervention, -5.0)
                self._log_event("Intervention Ignored", self.current_intervention, -5.0, "", f"Disregard count: {self.hint_disregard_count}")
                
                # Detect repeated disregard and force rotation (Phase 5 requirement)
                if self.hint_disregard_count >= 2:
                    self.bandit_engine.epsilon = 1.0 # Force exploration/rotation
                    
                self.intervention_active = False

        # Phase 6 Display Metrics
        cv2.putText(frame, f"Phase 6 Metrics (Logging to CSV):", (20, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        avg_reengage = np.mean(self.metrics['time_to_reengagement']) if self.metrics['time_to_reengagement'] else 0
        cv2.putText(frame, f"Avg Re-engage Time: {avg_reengage:.1f}s", (20, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Off-Task Duration: {self.metrics['off_task_duration']:.1f}s", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def main():
    print("Select Mode:")
    print("1: Active Intervention Mode (Phase 4-6 Active)")
    print("2: Baseline Experimental Mode (Logging only, No Scaffolding)")
    # For automated execution, default to Active Scaffolding
    mode_choice = '1' 
    baseline_mode = True if mode_choice == '2' else False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    system = DoubtDetectionSystem(baseline_mode=baseline_mode)
    
    print(f"Starting Scaffolding System (Baseline Mode: {baseline_mode})...")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1) 
        processed_frame = system.process_frame(frame)
        cv2.imshow("Cognitive Scaffolding (Phases 1-6)", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Session logged to experimental_validation_log.csv")

if __name__ == "__main__":
    main()
