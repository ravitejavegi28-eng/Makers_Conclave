"""
Smart Beach Safety Monitoring & Rescue System
==============================================
Features:
  - Real-time drowning detection (YOLO)
  - Risk Level analysis (LOW / MEDIUM / HIGH / CRITICAL)
  - Duration tracking (how long a person has been drowning)
  - Auto alert when drowning exceeds threshold
  - Risk Score calculation (0-100)
  - Person count and at-risk count
"""
import cv2
from ultralytics import YOLO
import os
import time
import winsound
import numpy as np
from collections import defaultdict

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# ─────────────────────────────────────────────
#  RISK ANALYSIS CONFIGURATION
# ─────────────────────────────────────────────
ALERT_DURATION_THRESHOLD = 3.0    # seconds of continuous drowning before CRITICAL alert
RISK_LEVELS = {
    "LOW":      (0, 30),     # Risk score 0-30
    "MEDIUM":   (31, 60),    # Risk score 31-60
    "HIGH":     (61, 80),    # Risk score 61-80
    "CRITICAL": (81, 100),   # Risk score 81-100
}
RISK_COLORS = {
    "LOW":      (0, 255, 0),     # Green
    "MEDIUM":   (0, 200, 255),   # Yellow/Orange
    "HIGH":     (0, 100, 255),   # Orange/Red
    "CRITICAL": (0, 0, 255),     # Red
}


class DrowningTracker:
    """Tracks drowning detections over time for risk analysis."""
    
    def __init__(self):
        self.drowning_start_times = {}   # track_id -> first_drowning_time
        self.drowning_durations = {}     # track_id -> total duration
        self.alert_triggered = {}        # track_id -> bool
        self.person_states = {}          # track_id -> last known state
        self.frame_drowning_count = 0
        self.frame_swimming_count = 0
        self.frame_out_of_water_count = 0
        self.total_alerts = 0
        self.max_risk_score = 0
        self.risk_history = []
    
    def calculate_risk_score(self, confidence, duration):
        """
        Calculate risk score (0-100) based on:
        - Detection confidence (0-1) → weighted 40%
        - Drowning duration (seconds) → weighted 60%
        """
        # Confidence component (0-40)
        conf_score = confidence * 40
        
        # Duration component (0-60)
        # Scales: 0s=0, 3s=30, 6s=45, 10s+=60
        if duration <= 0:
            dur_score = 0
        elif duration <= 3:
            dur_score = (duration / 3) * 30
        elif duration <= 6:
            dur_score = 30 + ((duration - 3) / 3) * 15
        else:
            dur_score = min(60, 45 + ((duration - 6) / 4) * 15)
        
        return min(100, conf_score + dur_score)
    
    def get_risk_level(self, risk_score):
        """Return risk level string based on score."""
        for level, (low, high) in RISK_LEVELS.items():
            if low <= risk_score <= high:
                return level
        return "CRITICAL"
    
    def update(self, detections, model_names, current_time):
        """Update tracker with new frame detections."""
        self.frame_drowning_count = 0
        self.frame_swimming_count = 0
        self.frame_out_of_water_count = 0
        
        active_ids = set()
        frame_risk_scores = []
        
        for i, (box, cls, conf) in enumerate(detections):
            class_name = model_names[int(cls)]
            confidence = float(conf)
            track_id = i  # Simple ID based on detection index
            active_ids.add(track_id)
            self.person_states[track_id] = class_name
            
            if class_name == "Drowning":
                self.frame_drowning_count += 1
                
                # Start tracking drowning duration
                if track_id not in self.drowning_start_times:
                    self.drowning_start_times[track_id] = current_time
                
                duration = current_time - self.drowning_start_times[track_id]
                self.drowning_durations[track_id] = duration
                
                # Calculate risk score
                risk_score = self.calculate_risk_score(confidence, duration)
                frame_risk_scores.append(risk_score)
                
                if risk_score > self.max_risk_score:
                    self.max_risk_score = risk_score
                
                # Check if alert should be triggered
                if duration >= ALERT_DURATION_THRESHOLD and not self.alert_triggered.get(track_id, False):
                    self.alert_triggered[track_id] = True
                    self.total_alerts += 1
                    
            elif class_name == "Swimming":
                self.frame_swimming_count += 1
                # Reset drowning tracking if person is now swimming
                if track_id in self.drowning_start_times:
                    del self.drowning_start_times[track_id]
                    self.alert_triggered[track_id] = False
                    
            elif class_name == "Person out of water":
                self.frame_out_of_water_count += 1
                if track_id in self.drowning_start_times:
                    del self.drowning_start_times[track_id]
                    self.alert_triggered[track_id] = False
        
        # Store overall frame risk
        if frame_risk_scores:
            self.risk_history.append(max(frame_risk_scores))
        else:
            self.risk_history.append(0)
        
        return frame_risk_scores
    
    def get_active_drowning_info(self):
        """Get info about currently drowning persons."""
        info = []
        for track_id, start_time in self.drowning_start_times.items():
            duration = self.drowning_durations.get(track_id, 0)
            info.append({
                "id": track_id,
                "duration": duration,
                "alert_triggered": self.alert_triggered.get(track_id, False)
            })
        return info


def draw_risk_overlay(frame, tracker, risk_scores, current_time):
    """Draw risk analysis overlay on the video frame."""
    h, w = frame.shape[:2]
    
    # ── Risk Dashboard Panel (top-right) ──
    panel_w, panel_h = 320, 220
    panel_x = w - panel_w - 10
    panel_y = 10
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    # Title
    cv2.putText(frame, "RISK ANALYSIS", (panel_x + 10, panel_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Current risk level
    if risk_scores:
        max_risk = max(risk_scores)
        risk_level = tracker.get_risk_level(max_risk)
        color = RISK_COLORS[risk_level]
    else:
        max_risk = 0
        risk_level = "LOW"
        color = RISK_COLORS["LOW"]
    
    cv2.putText(frame, f"Risk Level: {risk_level}", (panel_x + 10, panel_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Risk score bar
    bar_x = panel_x + 10
    bar_y = panel_y + 65
    bar_w = panel_w - 20
    bar_h = 15
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    fill_w = int(bar_w * (max_risk / 100))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
    cv2.putText(frame, f"{max_risk:.0f}/100", (bar_x + bar_w + 5, bar_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Person counts
    total = tracker.frame_drowning_count + tracker.frame_swimming_count + tracker.frame_out_of_water_count
    y_offset = panel_y + 105
    cv2.putText(frame, f"Total Persons: {total}", (panel_x + 10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"Swimming: {tracker.frame_swimming_count}", (panel_x + 10, y_offset + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(frame, f"Drowning: {tracker.frame_drowning_count}", (panel_x + 10, y_offset + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(frame, f"Out of Water: {tracker.frame_out_of_water_count}", (panel_x + 10, y_offset + 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
    
    # Alerts count
    cv2.putText(frame, f"Alerts Triggered: {tracker.total_alerts}", (panel_x + 10, y_offset + 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if tracker.total_alerts > 0 else (255, 255, 255), 1)
    
    # ── Drowning Duration Info (top-left) ──
    drowning_info = tracker.get_active_drowning_info()
    if drowning_info:
        # Alert banner
        alert_overlay = frame.copy()
        cv2.rectangle(alert_overlay, (10, 10), (300, 30 + len(drowning_info) * 35), (0, 0, 100), -1)
        cv2.addWeighted(alert_overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, "DROWNING DETECTED!", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        for idx, info in enumerate(drowning_info):
            y = 55 + idx * 35
            duration = info["duration"]
            risk_score = tracker.calculate_risk_score(0.8, duration)
            risk_level = tracker.get_risk_level(risk_score)
            
            text = f"Person {info['id']}: {duration:.1f}s"
            cv2.putText(frame, text, (15, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if info["alert_triggered"]:
                cv2.putText(frame, "ALERT!", (200, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # ── Flashing border for CRITICAL risk ──
    if risk_level == "CRITICAL" and int(current_time * 3) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)
    
    return frame


def run_detection(source_path=0, model_path=None, output_path=None):
    """
    Runs YOLO detection with risk analysis on a video file or webcam.
    """
    if model_path is None:
        model_path = os.path.join(SCRIPT_DIR, "models", "swim_drown_combined_all_v1_b12_best.pt")
    if output_path is None:
        output_path = os.path.join(SCRIPT_DIR, "output_result.mp4")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    print("=" * 60)
    print("  SMART BEACH SAFETY MONITORING & RESCUE SYSTEM")
    print("=" * 60)
    print(f"  Model: {os.path.basename(model_path)}")
    
    model = YOLO(model_path)
    
    # Print classes
    print(f"  Classes: {', '.join(model.names.values())}")
    
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        print(f"  Error: Could not open video source '{source_path}'")
        return
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_label = "Webcam" if source_path == 0 else os.path.basename(str(source_path))
    
    print(f"  Source: {source_label}")
    print(f"  Resolution: {width}x{height} | FPS: {fps}")
    if total_frames > 0:
        print(f"  Total Frames: {total_frames} | Duration: {total_frames/fps:.1f}s")
    print("-" * 60)
    print("  Risk Levels: LOW (0-30) | MEDIUM (31-60) | HIGH (61-80) | CRITICAL (81-100)")
    print(f"  Alert Threshold: {ALERT_DURATION_THRESHOLD}s of continuous drowning")
    print("  Press 'q' to stop")
    print("=" * 60)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize tracker
    tracker = DrowningTracker()
    start_time = time.time()
    frame_count = 0
    alert_sound_played = False
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = time.time() - start_time
            frame_count += 1
            
            # Run YOLO inference
            results = model(frame, conf=0.25, verbose=False)
            
            # Get detections
            boxes = results[0].boxes
            detections = []
            for box in boxes:
                detections.append((box.xyxy[0], box.cls[0], box.conf[0]))
            
            # Update risk tracker
            risk_scores = tracker.update(
                [(b, c, co) for b, c, co in detections],
                model.names,
                current_time
            )
            
            # Draw YOLO detections
            annotated_frame = results[0].plot()
            
            # Draw risk analysis overlay
            annotated_frame = draw_risk_overlay(annotated_frame, tracker, risk_scores, current_time)
            
            # Play alert sound for CRITICAL risk (Windows beep)
            if risk_scores and max(risk_scores) >= 81:
                if not alert_sound_played:
                    try:
                        winsound.Beep(1000, 200)  # 1000Hz for 200ms
                    except Exception:
                        pass
                    alert_sound_played = True
                    print(f"\n  🚨 CRITICAL ALERT at {current_time:.1f}s! Drowning detected!")
            else:
                alert_sound_played = False
            
            # Print periodic status
            if frame_count % 30 == 0:  # Every ~1 second
                max_risk = max(risk_scores) if risk_scores else 0
                level = tracker.get_risk_level(max_risk)
                total_persons = tracker.frame_drowning_count + tracker.frame_swimming_count + tracker.frame_out_of_water_count
                print(f"  [{current_time:.1f}s] Persons: {total_persons} | "
                      f"Drowning: {tracker.frame_drowning_count} | "
                      f"Risk: {level} ({max_risk:.0f}/100)")
            
            # Save and display
            out.write(annotated_frame)
            cv2.imshow("Beach Safety Monitor - Risk Analysis", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # ── Final Summary Report ──
        print("\n" + "=" * 60)
        print("  FINAL RISK ANALYSIS REPORT")
        print("=" * 60)
        print(f"  Total Frames Processed:  {frame_count}")
        print(f"  Total Duration:          {current_time:.1f} seconds")
        print(f"  Total Alerts Triggered:  {tracker.total_alerts}")
        print(f"  Max Risk Score Reached:  {tracker.max_risk_score:.0f}/100")
        print(f"  Max Risk Level:          {tracker.get_risk_level(tracker.max_risk_score)}")
        
        if tracker.risk_history:
            avg_risk = np.mean(tracker.risk_history)
            print(f"  Average Risk Score:      {avg_risk:.1f}/100")
            frames_high_risk = sum(1 for r in tracker.risk_history if r >= 61)
            print(f"  Frames at HIGH+ Risk:    {frames_high_risk} ({frames_high_risk/len(tracker.risk_history)*100:.1f}%)")
        
        print(f"\n  Output saved: {os.path.abspath(output_path)}")
        print("=" * 60)


if __name__ == "__main__":
    # OPTIONS:
    # 1. Webcam: video_source = 0
    # 2. Video file: video_source = os.path.join(SCRIPT_DIR, "your_video.mp4")
    
    video_source = 0
    
    # Available models:
    # - "swim_drown_combined_all_v1_b12_best.pt"
    # - "swim_drown_multi_person_clean_v1_best.pt"
    # - "swim_drown_prev_best.pt"
    chosen_model = os.path.join(SCRIPT_DIR, "models", "swim_drown_combined_all_v1_b12_best.pt")
    
    run_detection(source_path=video_source, model_path=chosen_model)
