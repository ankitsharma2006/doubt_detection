import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import math

class DoubtDetectionSystem:
    def __init__(self):
        # Mediapipe Face Mesh setup
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True, # Critical for iris/gaze tracking
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # System states
        self.state = "CALIBRATION" # CALIBRATION, MONITORING
        self.calibration_frames = 0
        self.CALIBRATION_DURATION = 150 # ~5 seconds at 30fps
        
        # Calibration Data Collection
        self.baseline_data = {
            'ear': [],       # Eye Aspect Ratio
            'brow': [],      # Brow Height
            'lip_dep': [],   # Lip Corner Depression
            'chin_raise': [], # Chin Raise
            'gaze_x': [],
            'gaze_y': []
        }
        
        # Individual Thresholds
        self.thresholds = {}
        
        # History for Phase 2 & 3 (Sensing and Disambiguation)
        self.history_length = 30 # 1 second window
        self.history = {
            'ear': deque(maxlen=self.history_length),
            'brow': deque(maxlen=self.history_length),
            'lip_dep': deque(maxlen=self.history_length),
            'chin_raise': deque(maxlen=self.history_length),
            'gaze_x': deque(maxlen=self.history_length),
            'gaze_y': deque(maxlen=self.history_length),
            'saccade_var': deque(maxlen=self.history_length)
        }
        
        # Phase 3 Output State
        self.cognitive_state = "Neutral"

    def _euclidean_distance(self, p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def extract_features(self, landmarks):
        # 1. Eye Aspect Ratio (EAR) for AU7 / AU43
        # Left eye: vertical (159, 145), (158, 153), horizontal (33, 133)
        left_v1 = self._euclidean_distance(landmarks[159], landmarks[145])
        left_v2 = self._euclidean_distance(landmarks[158], landmarks[153])
        left_h = self._euclidean_distance(landmarks[33], landmarks[133])
        left_ear = (left_v1 + left_v2) / (2.0 * left_h)
        
        # Right eye: vertical (386, 374), (385, 380), horizontal (362, 263)
        right_v1 = self._euclidean_distance(landmarks[386], landmarks[374])
        right_v2 = self._euclidean_distance(landmarks[385], landmarks[380])
        right_h = self._euclidean_distance(landmarks[362], landmarks[263])
        right_ear = (right_v1 + right_v2) / (2.0 * right_h)
        
        ear = (left_ear + right_ear) / 2.0
        
        # 2. Brow Height for AU4
        # Distance between inner eyebrows and nose root / eyes
        # Left inner brow: 107, Right inner brow: 336
        # Nose bridge: 8
        left_brow = self._euclidean_distance(landmarks[107], landmarks[8])
        right_brow = self._euclidean_distance(landmarks[336], landmarks[8])
        brow_height = (left_brow + right_brow) / 2.0
        
        # 3. Lip Corner Depression (AU15)
        # Corners: 61 (left), 291 (right)
        # Lower lip center: 17
        lip_left = landmarks[61].y - landmarks[17].y 
        lip_right = landmarks[291].y - landmarks[17].y
        lip_dep = (lip_left + lip_right) / 2.0
        
        # 4. Chin Raiser (AU17)
        # Chin: 152, Lower lip center: 17
        chin_raise = self._euclidean_distance(landmarks[152], landmarks[17])
        
        # 5. Gaze Vector (Iris center relative to eye bounding box)
        # Iris centers are 468 (left) and 473 (right) when refine_landmarks=True
        left_iris = landmarks[468]
        right_iris = landmarks[473]
        
        # Normalize relative to eye corners
        left_gaze_x = (left_iris.x - landmarks[33].x) / left_h
        left_gaze_y = (left_iris.y - landmarks[159].y) / left_v1
        
        right_gaze_x = (right_iris.x - landmarks[362].x) / right_h
        right_gaze_y = (right_iris.y - landmarks[386].y) / right_v1
        
        gaze_x = (left_gaze_x + right_gaze_x) / 2.0
        gaze_y = (left_gaze_y + right_gaze_y) / 2.0
        
        return {
            'ear': ear,
            'brow': brow_height,
            'lip_dep': lip_dep,
            'chin_raise': chin_raise,
            'gaze_x': gaze_x,
            'gaze_y': gaze_y
        }

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            cv2.putText(frame, "No Face Detected", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame
            
        landmarks = results.multi_face_landmarks[0].landmark
        features = self.extract_features(landmarks)
        
        if self.state == "CALIBRATION":
            self._run_phase1_calibration(features, frame)
        elif self.state == "MONITORING":
            self._run_phase2_and_3(features, frame)
            
        return frame
        
    def _run_phase1_calibration(self, features, frame):
        # PHASE 1: Per-User Baseline Calibration
        self.baseline_data['ear'].append(features['ear'])
        self.baseline_data['brow'].append(features['brow'])
        self.baseline_data['lip_dep'].append(features['lip_dep'])
        self.baseline_data['chin_raise'].append(features['chin_raise'])
        self.baseline_data['gaze_x'].append(features['gaze_x'])
        self.baseline_data['gaze_y'].append(features['gaze_y'])
        
        self.calibration_frames += 1
        
        progress = int((self.calibration_frames / self.CALIBRATION_DURATION) * 100)
        cv2.putText(frame, f"Phase 1: Calibrating... {progress}%", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, "Please look naturally at the screen.", (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        
        if self.calibration_frames >= self.CALIBRATION_DURATION:
            # Compute baseline thresholds
            self.thresholds['ear_mean'] = np.mean(self.baseline_data['ear'])
            self.thresholds['ear_std'] = np.std(self.baseline_data['ear'])
            
            self.thresholds['brow_mean'] = np.mean(self.baseline_data['brow'])
            self.thresholds['brow_std'] = np.std(self.baseline_data['brow'])
            
            self.thresholds['lip_mean'] = np.mean(self.baseline_data['lip_dep'])
            self.thresholds['lip_std'] = np.std(self.baseline_data['lip_dep'])
            
            self.thresholds['chin_mean'] = np.mean(self.baseline_data['chin_raise'])
            self.thresholds['chin_std'] = np.std(self.baseline_data['chin_raise'])
            
            self.thresholds['theta_brow'] = self.thresholds['brow_mean'] - (1.2 * self.thresholds['brow_std']) # Lower distance = furrowed
            self.thresholds['theta_lid_tight'] = self.thresholds['ear_mean'] - (1.0 * self.thresholds['ear_std']) # Slightly closed = tight/squint
            self.thresholds['theta_lid_droop'] = self.thresholds['ear_mean'] - (2.5 * self.thresholds['ear_std']) # Very closed = droop
            self.thresholds['theta_lip_dep'] = self.thresholds['lip_mean'] + (1.5 * self.thresholds['lip_std']) # Higher distance = depressed lips
            self.thresholds['theta_chin_raise'] = self.thresholds['chin_mean'] - (1.5 * self.thresholds['chin_std']) # Lower distance = raised chin
            
            # Gaze baseline variance
            self.thresholds['gaze_var_baseline'] = np.var(self.baseline_data['gaze_x']) + np.var(self.baseline_data['gaze_y'])
            
            self.state = "MONITORING"
            print("Calibration Complete. Thresholds:", self.thresholds)

    def _run_phase2_and_3(self, features, frame):
        # PHASE 2: Real-Time Optical Sensing
        self.history['ear'].append(features['ear'])
        self.history['brow'].append(features['brow'])
        self.history['lip_dep'].append(features['lip_dep'])
        self.history['chin_raise'].append(features['chin_raise'])
        self.history['gaze_x'].append(features['gaze_x'])
        self.history['gaze_y'].append(features['gaze_y'])
        
        # Calculate Action Units Activations based on Phase 1 thresholds
        au4_active = features['brow'] < self.thresholds['theta_brow']
        au7_active = features['ear'] < self.thresholds['theta_lid_tight'] and features['ear'] > self.thresholds['theta_lid_droop']
        au15_active = features['lip_dep'] > self.thresholds['theta_lip_dep']
        au17_active = features['chin_raise'] < self.thresholds['theta_chin_raise']
        au43_active = features['ear'] < self.thresholds['theta_lid_droop']
        
        # Calculate Micro-saccades (Gaze variance over window)
        if len(self.history['gaze_x']) == self.history_length:
            var_x = np.var(self.history['gaze_x'])
            var_y = np.var(self.history['gaze_y'])
            total_gaze_var = var_x + var_y
            self.history['saccade_var'].append(total_gaze_var)
            
            avg_gaze_var = np.mean(self.history['saccade_var']) if len(self.history['saccade_var']) > 0 else total_gaze_var
            
            # Threshold for micro-saccades vs spatial freezing
            # If variance is greater than baseline variance * 1.5, we consider it active saccades
            active_saccades = total_gaze_var > (self.thresholds['gaze_var_baseline'] * 1.5)
            
            # PHASE 3: Doubt versus Deep-Focus Disambiguation
            # Pure Optical Disambiguation Matrix
            if au4_active and active_saccades:
                self.cognitive_state = "Productive Struggle (Deep Focus)"
                color = (0, 255, 0) # Green
            elif au4_active and not active_saccades:
                self.cognitive_state = "Unresolved Doubt (Impasse)"
                color = (0, 0, 255) # Red
            elif au43_active:
                self.cognitive_state = "Fatigue / Eyelid Droop"
                color = (0, 165, 255) # Orange
            else:
                self.cognitive_state = "Neutral / On-Task"
                color = (255, 255, 255)
        else:
            self.cognitive_state = "Buffering Gaze Data..."
            color = (200, 200, 200)
            
        # Display Information on Screen
        cv2.putText(frame, f"Phase 2 & 3: Sensing & Disambiguation", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"State: {self.cognitive_state}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        # Display raw AU states for debugging/verification
        cv2.putText(frame, f"AU4 (Brow Lowerer): {au4_active}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"AU7 (Squint): {au7_active}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"AU15 (Lip Depressor): {au15_active}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"AU17 (Chin Raiser): {au17_active}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"AU43 (Droop): {au43_active}", (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    system = DoubtDetectionSystem()
    
    print("Starting Optical Doubt-Detection System...")
    print("Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1) # Mirror display
        
        # Process frame through the Phase 1-3 pipeline
        processed_frame = system.process_frame(frame)
        
        cv2.imshow("Optical Doubt-Detection System (Phases 1-3)", processed_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
