# AI-Powered Smart Beach Safety Monitoring and Rescue System

An intelligent real-time beach safety monitoring and drowning detection system using AI computer vision (YOLOv8), automated risk analysis, and alert systems.

---

## 📌 Project Overview
Lifeguards cannot continuously monitor large beach areas due to fatigue, blind spots, and vast distances. This project solves this by using AI to analyze camera feeds in real-time, detect drowning behavior, calculate live safety risk scores, and alert emergency responders instantly to reduce rescue response time.

---

## ⚡ Key Features
* **Real-Time Drowning Detection:** Powered by a customized YOLOv8 object detection model.
* **Smart Risk Analysis System:** Calculates risk scores (0-100) based on detection confidence and continuous drowning duration.
* **Dynamic Risk Levels:** Classifies threat levels into `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`.
* **Duration Tracking:** Tracks exactly how many seconds a person has been showing drowning signs.
* **Automated Audio Alerts:** Generates a siren alert sound when risk reaches `CRITICAL` (> 3 seconds of continuous drowning).
* **Person Counting:** Monitors and counts people swimming, drowning, or out of water in the frame.
* **Visual Safety Dashboard:** Features a clean, professional overlay panel on top of the live video stream showing real-time statistics.

---

## 📂 Project Directory Structure
```text
Smart_Beach_Safety_System/
  ├── models/
  │     ├── swim_drown_combined_all_v1_b12_best.pt    # Main YOLOv8 combined model
  │     ├── swim_drown_multi_person_clean_v1_best.pt  # Optimized for crowds
  │     └── swim_drown_prev_best.pt                  # Baseline model
  ├── run_detection.py      # Real-time detection & live risk dashboard (webcam/video)
  ├── analyze_accuracy.py   # Runs on a video file and generates a full accuracy report
  ├── model_info.py         # Inspects model architecture and target classes
  ├── requirements.txt      # List of dependencies
  └── README.md             # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Requirements
Ensure you have Python 3.8+ installed on your computer.

### 2. Install Dependencies
Open your Command Prompt or PowerShell in the project directory and run:
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the System

### 1. Live Safety Monitor (Webcam / Live Feed)
To run the live detection dashboard using your webcam:
```bash
python run_detection.py
```
*Press **'q'** on your keyboard to close the live feed window.*

### 2. Test a Video File
If you have a video of a swimming pool or beach to test:
1. Place the video inside the project folder.
2. Open `run_detection.py` and modify line 301 to:
   ```python
   video_source = "your_video_filename.mp4"
   ```
3. Run the script:
   ```bash
   python run_detection.py
   ```

### 3. Generate Accuracy & Risk Report
To get the exact detection accuracy percentage and a full analysis on a video file:
1. Make sure your video is named `test_video.mp4` (or change the name in `analyze_accuracy.py` line 222).
2. Run the script:
   ```bash
   python analyze_accuracy.py
   ```

### 4. Check Model Configuration
To inspect what classes the models are trained to detect:
```bash
python model_info.py
```

---

## 🛡️ Risk Classification Level Chart

| Risk Level | Score Range | Color Code | Action Required |
|---|---|---|---|
| **LOW** | 0 - 30 | 🟢 Green | Normal activity, monitor normally. |
| **MEDIUM** | 31 - 60 | 🟡 Yellow | Swimmer active, monitor closely. |
| **HIGH** | 61 - 80 | 🟠 Orange | Suspicious movement pattern, standby. |
| **CRITICAL** | 81 - 100 | 🔴 Red | **Drowning confirmed! Siren triggered. Alert lifeguards.** |

---

## 🎓 Expected Benefits
* **24/7 Monitoring:** Works continuously without fatigue.
* **Instant Alerts:** Reduces rescue latency from minutes to seconds.
* **Drone Integration Ready:** GPS location can be shared directly with automated rescue drones carrying flotation devices.
