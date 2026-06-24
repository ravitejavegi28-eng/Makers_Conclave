"""
Swimming/Drowning Detection - Accuracy & Risk Analysis Report
Processes a video and generates a detailed accuracy + risk report.
"""
import cv2
from ultralytics import YOLO
import os
import time
import numpy as np

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Risk thresholds
ALERT_DURATION_THRESHOLD = 3.0  # seconds


def analyze_model_accuracy(video_path, model_path=None):
    """Processes a video file and prints accuracy + risk analysis report."""
    if model_path is None:
        model_path = os.path.join(SCRIPT_DIR, "models", "swim_drown_combined_all_v1_b12_best.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        print(f"\nCopy your video into: {SCRIPT_DIR}")
        print("Then rename it to 'test_video.mp4' or update the filename below.")
        return

    print("=" * 60)
    print("  ACCURACY & RISK ANALYSIS REPORT")
    print("=" * 60)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"  Video:    {os.path.basename(video_path)}")
    print(f"  Model:    {os.path.basename(model_path)}")
    print(f"  Frames:   {total_frames} | FPS: {fps:.0f} | Duration: {duration:.1f}s")
    print(f"  Classes:  {', '.join(model.names.values())}")
    print("-" * 60)
    print("  Processing...\n")

    # Statistics
    detections_per_class = {name: [] for name in model.names.values()}
    frames_with_detections = 0
    frames_with_drowning = 0
    processed_frames = 0
    max_drowning_confidence = 0
    drowning_durations = []  # list of continuous drowning durations
    current_drowning_start = None
    risk_scores = []
    alert_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        processed_frames += 1
        results = model(frame, conf=0.25, verbose=False)

        has_detection = False
        has_drowning = False

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                detections_per_class[class_name].append(confidence)
                has_detection = True

                if class_name == "Drowning":
                    has_drowning = True
                    if confidence > max_drowning_confidence:
                        max_drowning_confidence = confidence

        if has_detection:
            frames_with_detections += 1
        if has_drowning:
            frames_with_drowning += 1
            if current_drowning_start is None:
                current_drowning_start = processed_frames
        else:
            if current_drowning_start is not None:
                dur_frames = processed_frames - current_drowning_start
                dur_seconds = dur_frames / fps if fps > 0 else 0
                drowning_durations.append(dur_seconds)
                if dur_seconds >= ALERT_DURATION_THRESHOLD:
                    alert_count += 1
                current_drowning_start = None

        # Progress
        if processed_frames % 50 == 0 or processed_frames == total_frames:
            pct = processed_frames / total_frames * 100 if total_frames > 0 else 0
            print(f"  Progress: {processed_frames}/{total_frames} ({pct:.0f}%)")

    # Handle ongoing drowning at end of video
    if current_drowning_start is not None:
        dur_frames = processed_frames - current_drowning_start
        dur_seconds = dur_frames / fps if fps > 0 else 0
        drowning_durations.append(dur_seconds)
        if dur_seconds >= ALERT_DURATION_THRESHOLD:
            alert_count += 1

    cap.release()

    # ── ACCURACY REPORT ──
    print("\n" + "=" * 60)
    print("  SECTION 1: DETECTION ACCURACY")
    print("=" * 60)
    print(f"  Frames Processed:        {processed_frames}")
    detection_rate = frames_with_detections / processed_frames * 100 if processed_frames > 0 else 0
    print(f"  Detection Rate:          {detection_rate:.1f}% of frames")

    total_detections = 0
    all_confidences = []

    for class_name, confidences in detections_per_class.items():
        print(f"\n  Class: {class_name.upper()}")
        if len(confidences) > 0:
            avg = np.mean(confidences) * 100
            high = np.max(confidences) * 100
            low = np.min(confidences) * 100
            print(f"    Detections:          {len(confidences)}")
            print(f"    Average Confidence:  {avg:.1f}%")
            print(f"    Highest Confidence:  {high:.1f}%")
            print(f"    Lowest Confidence:   {low:.1f}%")
            total_detections += len(confidences)
            all_confidences.extend(confidences)
        else:
            print(f"    No detections found.")

    # ── RISK ANALYSIS REPORT ──
    print("\n" + "=" * 60)
    print("  SECTION 2: RISK ANALYSIS")
    print("=" * 60)

    drowning_rate = frames_with_drowning / processed_frames * 100 if processed_frames > 0 else 0
    print(f"  Frames with Drowning:    {frames_with_drowning} ({drowning_rate:.1f}%)")
    print(f"  Max Drowning Confidence: {max_drowning_confidence * 100:.1f}%")

    if drowning_durations:
        print(f"\n  Drowning Episodes:       {len(drowning_durations)}")
        print(f"  Longest Episode:         {max(drowning_durations):.1f} seconds")
        print(f"  Average Episode:         {np.mean(drowning_durations):.1f} seconds")
        print(f"  Total Drowning Time:     {sum(drowning_durations):.1f} seconds")
    else:
        print(f"\n  Drowning Episodes:       0")

    print(f"\n  Alerts Triggered:        {alert_count}")
    print(f"  (Alert threshold: {ALERT_DURATION_THRESHOLD}s continuous drowning)")

    # Risk score calculation
    if frames_with_drowning > 0:
        risk_score = min(100, (drowning_rate * 0.3) + (max_drowning_confidence * 100 * 0.3) +
                         (min(alert_count * 15, 40)))
    else:
        risk_score = 0

    if risk_score >= 81:
        risk_level = "CRITICAL"
    elif risk_score >= 61:
        risk_level = "HIGH"
    elif risk_score >= 31:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    print(f"\n  Overall Risk Score:      {risk_score:.0f}/100")
    print(f"  Risk Level:              {risk_level}")

    # ── FINAL VERDICT ──
    print("\n" + "=" * 60)
    print("  SECTION 3: FINAL VERDICT")
    print("=" * 60)

    if total_detections == 0:
        print("  The model did not detect anything in this video.")
        print("  Try a different video or lower the confidence threshold.")
    else:
        overall_avg = np.mean(all_confidences) * 100
        print(f"  Total Detections:        {total_detections}")
        print(f"  Overall Avg Confidence:  {overall_avg:.1f}%")
        print()

        if overall_avg >= 85:
            print("  ACCURACY VERDICT: EXCELLENT (85%+)")
            print("  YES - The model is detecting persons accurately!")
        elif overall_avg >= 70:
            print("  ACCURACY VERDICT: GOOD (70-85%)")
            print("  YES - The model detects persons with solid accuracy.")
        elif overall_avg >= 50:
            print("  ACCURACY VERDICT: MODERATE (50-70%)")
            print("  The model detects but confidence is average.")
        else:
            print("  ACCURACY VERDICT: LOW (<50%)")
            print("  The model is struggling with this video.")

        if risk_level in ["HIGH", "CRITICAL"]:
            print(f"\n  RISK VERDICT: {risk_level} - Immediate intervention needed!")
        elif risk_level == "MEDIUM":
            print(f"\n  RISK VERDICT: MEDIUM - Monitor closely.")
        else:
            print(f"\n  RISK VERDICT: LOW - Situation appears safe.")

    print("=" * 60)


if __name__ == "__main__":
    target_video = os.path.join(SCRIPT_DIR, "test_video.mp4")
    target_model = os.path.join(SCRIPT_DIR, "models", "swim_drown_combined_all_v1_b12_best.pt")
    analyze_model_accuracy(target_video, target_model)
