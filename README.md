# Driver Drowsiness Detection System

A real-time computer vision and IoT prototype for recognizing visual indicators associated with driver fatigue and distraction. It combines trained YOLO models, MediaPipe facial landmarks, temporal state logic and a PyQt desktop interface with an optional MQTT-connected embedded alert subsystem.

**Python · Ultralytics YOLO · MediaPipe · OpenCV · PyQt5 · MQTT**

## Key capabilities

- Webcam or recorded-video analysis with a live desktop dashboard.
- Model-based face, eye-state and yawn detection.
- Facial-landmark head-pose estimation (pitch and roll).
- Temporal tracking of blinks, prolonged eye closure, yawning and head tilt.
- State machine distinguishing normal, drowsy, distracted, no-face and head-tilt conditions.
- Background capture and processing threads; Qt signals safely deliver frames and statistics to the UI.
- Optional MQTT integration with connection monitoring, retry handling and duplicate-message suppression.

## Architecture

```mermaid
flowchart TD
    V[Webcam or video file] --> C[OpenCV capture]
    C --> Q[Frame queue]
    Q --> Y[YOLO face and feature models]
    Q --> M[MediaPipe head pose]
    Y --> S[Temporal driver-state logic]
    M --> S
    S --> U[PyQt dashboard]
    S --> A[MQTT event layer]
    A --> E[Embedded alert prototype]
```

The application uses multiple visual signals instead of treating a single image as proof of fatigue. DriverState represents the monitored states, UiBus communicates across threads, and MqttService isolates optional messaging from the vision application.

## Technology stack

| Area | Tools |
| --- | --- |
| Vision and ML | Ultralytics YOLO, OpenCV, MediaPipe, PyTorch |
| Numerical processing | NumPy |
| Desktop | PyQt5, Qt signals, Python threads and queues |
| IoT | Paho MQTT, ESP32 / Arduino firmware |

## Repository structure

```text
Final Interface.py     Desktop application and monitoring logic
Models/                Face model
runs/detect/           Trained eye and yawn model outputs
train/                 Model training materials
arduino_code/          Embedded alert implementation
requirements.txt       Python dependencies
```

## Local demonstration

Use a Python environment compatible with MediaPipe, PyTorch and the other listed dependencies. From the repository root:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system
python -m pip install -r requirements.txt
python "Final Interface.py"
```

The application expects trained weights in Models/yolov8n_face.pt, runs/detect/eye_detect/weights/best.pt and runs/detect/yawn_detect/weights/best.pt. Ensure these artifacts are available. For a local visual demonstration, disable MQTT with MQTT_ENABLED = False or configure your own isolated broker. Test with prerecorded footage or in a stationary setting.

## Evaluation and limitations

The project illustrates the integration of machine learning, concurrent video processing, state transitions and hardware messaging. It is an experimental prototype, not a certified driver-monitoring or road-safety device. Camera placement, lighting, occlusion, individual differences and model errors can affect predictions. No independently verified accuracy, latency or safety certification is claimed.

**Do not rely on this application for driving decisions or use it as a substitute for adequate rest.** Further work includes representative evaluation, robust hardware integration, automated testing and secure communication.

**Author:** Bashar Alkhawlani — AI, Computer Vision & Embedded Systems.
