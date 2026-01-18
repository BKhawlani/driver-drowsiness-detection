# 🚗 Driver Drowsiness Detection System

A **real-time driver drowsiness detection system** that combines **computer vision**, **machine learning**, and **IoT integration** to enhance road safety.
The system detects signs of driver fatigue such as **eye closure** and **yawning**, then triggers a **physical alarm device (ESP32)** via **MQTT communication**.

---

## 📌 Project Motivation

Driver drowsiness is one of the leading causes of traffic accidents worldwide.
Traditional vehicle safety systems cannot monitor the driver’s physiological state.
This project aims to build an **intelligent, low-cost, and real-time solution** that actively monitors driver alertness and responds immediately when a dangerous state is detected.

---

## 🧠 System Overview

The project consists of **two main subsystems**:

1. **Vision-Based Drowsiness Detection System (PC Side)**
2. **Physical Alert System using ESP32 (IoT Side)**

These two systems communicate wirelessly using the **MQTT protocol**.

---

## 📷 Data Sources & Feature Extraction

### 👁️ Eye Closure Detection

Eye-related features are extracted using **facial landmark detection**.
The project relies on **geometric relationships** between eye landmarks rather than raw images.

* Facial landmarks are detected using:

  * **Dlib (68-point facial landmark model)**
  * or **MediaPipe Face Mesh** (for higher accuracy and real-time performance)

#### Eye Aspect Ratio (EAR)

The **Eye Aspect Ratio (EAR)** measures eye openness based on landmark distances.

[
EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 ||p_1 - p_4||}
]

* High EAR → Eyes open
* Low EAR (for consecutive frames) → Eyes closed → Drowsiness indicator

This method does **not require a training dataset**, making it robust and efficient.

---

### 😮 Yawning Detection (Mouth Analysis)

Yawning is detected using the **Mouth Aspect Ratio (MAR)**:

* Mouth landmarks are extracted from the same facial landmark model.
* A sustained increase in MAR indicates yawning behavior.

Yawning data is derived from:

* **Real-time webcam frames**
* Geometric measurements, not pre-labeled images

This avoids dataset bias and improves generalization across users.

---

## 🧪 Decision Logic

The system combines multiple indicators:

* Eye Aspect Ratio (EAR)
* Mouth Aspect Ratio (MAR)
* Duration of eye closure (frame-based threshold)

```text
If EAR < threshold for N consecutive frames
OR
MAR > threshold for T duration
→ Driver is considered DROWSY
```

This multi-condition approach reduces false positives.

---

## 🔊 IoT-Based Physical Alarm System (ESP32)

### ⚙️ Hardware Components

* ESP32 microcontroller
* Buzzer / Alarm module
* Wi-Fi connectivity

---

### 📡 MQTT Communication

To trigger a **real physical alarm**, the system uses **MQTT**, a lightweight IoT messaging protocol.

#### Why MQTT?

* Low latency
* Lightweight
* Reliable for real-time communication
* Ideal for embedded systems

---

### 🔁 Communication Flow

1. The Python application publishes a message when drowsiness is detected.
2. The ESP32 subscribes to a specific MQTT topic.
3. Upon receiving the message, the ESP32 activates the alarm.

```text
PC (Python) → MQTT Broker → ESP32 → Alarm
```

---

### 📤 MQTT Message Example

```json
{
  "status": "DROWSY",
  "timestamp": "2026-01-18 14:32:10"
}
```

---

## 🔌 ESP32 Alarm Logic

* The ESP32 listens continuously to the MQTT topic.
* When a `"DROWSY"` message is received:

  * A buzzer is activated
  * Optional LED indicator is triggered

This ensures the driver receives **immediate physical feedback**.

---

## 🖥️ Software Stack

### PC Side

* Python
* OpenCV
* NumPy
* Dlib / MediaPipe
* Scikit-learn
* Paho-MQTT

### IoT Side

* ESP32 (Arduino Framework)
* Wi-Fi
* MQTT Client Library

---

## ⏱️ Real-Time Performance

* Processes video frames in milliseconds
* Operates smoothly on standard webcams
* No specialized hardware required

---

## 🧩 Challenges & Solutions

| Challenge             | Solution                     |
| --------------------- | ---------------------------- |
| Lighting variations   | Adaptive thresholds          |
| Face angle changes    | Continuous landmark tracking |
| False positives       | Time-based detection         |
| Real-time constraints | Lightweight computations     |

---

## 🚀 Future Improvements

* Deep learning-based eye state classification
* Mobile deployment
* Vehicle CAN bus integration
* Driver personalization profiles

---

## 👨‍💻 Author

**Bashar Alkhawlani**
Computer Engineering Student
AI • Computer Vision • Embedded Systems

---

## ⭐ Why This Project Stands Out

* Real-world safety application
* Real-time computer vision
* IoT + AI integration
* Physical hardware interaction
* Industry-relevant architecture

---

*If this project helped you, feel free to give it a ⭐ on GitHub!*
