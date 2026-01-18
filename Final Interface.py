
import sys
import time
import math
import queue
import threading
from enum import Enum
import cv2
import numpy as np
import paho.mqtt.client as mqtt
from PyQt5.QtWidgets import (
    QApplication, QLabel, QMainWindow, QHBoxLayout,
    QVBoxLayout, QWidget, QPushButton, QFileDialog, QComboBox
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, pyqtSignal, QObject

from ultralytics import YOLO
import mediapipe as mp

# =========================================================================
# 1) CONFIG IOT
# =========================================================================
MQTT_BROKER = "192.168.43.38"
MQTT_PORT = 1883
MQTT_TOPIC = "car/drowsiness"
MQTT_ENABLED = True  # Set to False to disable MQTT if not needed

# Detection thresholds
FACE_CONF_MIN = 0.55
YAWN_CONF_MIN = 0.70
PITCH_MAX_ABS_DEG = 25
SIDE_ASPECT_RATIO_MIN = 0.55

# Head tilt detection thresholds (drowsiness/falling asleep indicators)
HEAD_TILT_LEFT_THRESHOLD = 15  # degrees (negative roll - head tilts left)
HEAD_TILT_RIGHT_THRESHOLD = 15  # degrees (positive roll - head tilts right)
HEAD_DROP_THRESHOLD = 30  # degrees (positive pitch - head drops forward/down)
HEAD_TILT_DURATION_THRESHOLD = 3.0  # seconds - indicates falling asleep

# Drowsiness logic
DROWSINESS_THRESHOLD_YAWNS = 5
DROWSINESS_WINDOW_YAWNS_SEC = 120
DROWSINESS_EYE_CLOSURE_SEC = 3.0

# Blink logic
BLINK_MAX_SEC = 0.40
EYE_OPEN_RECOVERY_FACTOR = 2.0

# Performance tuning
FACE_DETECT_EVERY_N_FRAMES = 5
QUEUE_MAXSIZE = 2

# MQTT anti-spam
MQTT_MIN_PUBLISH_INTERVAL_SEC = 0.8

# =========================================================================
# 2) HELPERS
# =========================================================================

def safe_crop(img, x1, y1, x2, y2): # görüntüyü kırpma
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]

def get_pitch(face_landmarks, w, h): # eğimi belirleme
    """Pitch angle in degrees using nose +  eye inner corners."""
    if not face_landmarks:
        return 0.0

    nose = face_landmarks.landmark[1]
    left_eye = face_landmarks.landmark[33]
    right_eye = face_landmarks.landmark[263]

    nx, ny = nose.x * w, nose.y * h
    lx, ly = left_eye.x * w, left_eye.y * h
    rx, ry = right_eye.x * w, right_eye.y * h

    eye_mid_y = (ly + ry) / 2.0
    eye_dist_x = abs(lx - rx)
    if eye_dist_x < 1e-6:
        return 0.0

    pitch = math.degrees(math.atan2(ny - eye_mid_y, eye_dist_x))
    return float(pitch)

def get_roll(face_landmarks, w, h): # bas egimi hesaplama 
    if not face_landmarks:
        return 0.0
    
    # Use inner eye corners for accurate tilt detection
    left_eye = face_landmarks.landmark[33]
    right_eye = face_landmarks.landmark[263]
    
    lx, ly = left_eye.x * w, left_eye.y * h
    rx, ry = right_eye.x * w, right_eye.y * h #koordinatlari pixeler donusturme
    
    # Calculate angle of line connecting eyes
    delta_y = ry - ly 
    delta_x = rx - lx
    
    if abs(delta_x) < 1e-6: 
        return 0.0
    
    # Roll angle: positive = tilt right, negative = tilt left
    roll = math.degrees(math.atan2(delta_y, delta_x)) #aci hesaplama 
    
    return float(roll)

def get_head_pose(face_landmarks, w, h):
    """Get both pitch and roll angles for complete head pose (drowsiness detection)."""
    pitch = get_pitch(face_landmarks, w, h)
    roll = get_roll(face_landmarks, w, h)
    return pitch, roll

# =========================================================================
# 3) STATE MACHINE
# =========================================================================
class DriverState(Enum):
    NORMAL = "NORMAL"
    DROWSY = "DROWSY"
    NO_FACE = "No_face"
    DISTRACTED = "DISTRACTED" #sürücü yola bakmıyordur 
    HEAD_TILT = "HEAD_TILT"   #Sürücünün başı sağa veya sola eğilmiştir
    RESET="RESET"

# =========================================================================
# 4) THREAD-SAFE UI BUS
# =========================================================================
class UiBus(QObject):
    frame_ready = pyqtSignal(np.ndarray)
    stats_ready = pyqtSignal(dict)
    state_ready = pyqtSignal(str, str)
    direction_ready = pyqtSignal(str, str)
    video_ended = pyqtSignal()
    head_tilt_ready = pyqtSignal(str, str)
    mqtt_status_ready = pyqtSignal(str, str)  

# =========================================================================
# 5) MQTT WRAPPER (IMPROVED ERROR HANDLING)
# =========================================================================
class MqttService:
    def __init__(self, broker, port, enabled=True):
        self.broker = broker
        self.port = port
        self.enabled = enabled
        self.client = None
        self.connected = False
        self.last_publish_time = 0.0
        self.last_payload = None
        self.connection_attempts = 0
        self.max_connection_attempts = 3
        self.reconnect_delay = 5.0 
        self.last_reconnect_attempt = 0.0

        if not self.enabled:
            print("MQTT is disabled")
            return

        try:
            self.client = mqtt.Client()
            self.client.on_connect = self._on_connect
            self.client.on_disconnect = self._on_disconnect
            
            # Set timeout to prevent hanging
            self.client.connect(self.broker, self.port, 60)
            self.client.loop_start()
            self.connection_attempts += 1
            print(f"MQTT connection initiated to {self.broker}:{self.port}")
        except Exception as e:
            print(f"MQTT initial connection error: {e}")
            print("Application will continue without MQTT functionality")
            self.enabled = False
            self.client = None

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.connected = True
            self.connection_attempts = 0
            print("✓ MQTT connected successfully")
        else:
            self.connected = False
            print(f"✗ MQTT connection failed with code {rc}")
            error_messages = {
                1: "Incorrect protocol version",
                2: "Invalid client identifier",
                3: "Server unavailable",
                4: "Bad username or password",
                5: "Not authorized"
            }
            print(f"  Reason: {error_messages.get(rc, 'Unknown error')}")

    def _on_disconnect(self, client, userdata, rc):
        was_connected = self.connected
        self.connected = False
        if was_connected:
            print(f"MQTT disconnected (rc={rc})")

    def publish_state(self, topic, payload):
        if not self.enabled or self.client is None:
            return

        now = time.time()

        # Anti-spam logic
        if payload == self.last_payload and (now - self.last_publish_time) < MQTT_MIN_PUBLISH_INTERVAL_SEC:
            return

        try:
            # Try to reconnect if disconnected (with rate limiting)
            if not self.connected:
                if (now - self.last_reconnect_attempt) > self.reconnect_delay: #her 5 saniye dene 
                    if self.connection_attempts < self.max_connection_attempts:
                        print(f"Attempting MQTT reconnection ({self.connection_attempts + 1}/{self.max_connection_attempts})...")
                        try:
                            self.client.reconnect()
                            self.connection_attempts += 1
                            self.last_reconnect_attempt = now
                        except Exception as e:
                            print(f"MQTT reconnection failed: {e}")
                            if self.connection_attempts >= self.max_connection_attempts:
                                print("Max reconnection attempts reached. MQTT will be disabled.")
                                self.enabled = False
                    else:
                        # Don't spam reconnection attempts
                        pass
                return

            # Publish if connected
            result = self.client.publish(topic, payload)
            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                self.last_publish_time = now
                self.last_payload = payload
            else:
                print(f"MQTT publish failed with code {result.rc}")
                
        except Exception as e:
            print(f"MQTT publish error: {e}")
            # Don't crash - just log the error

    def get_status(self):
        """Return current MQTT connection status"""
        if not self.enabled:
            return "MQTT Disabled", "#888888"
        elif self.connected:
            return "MQTT Connected ✓", "#00FF88"
        elif self.connection_attempts >= self.max_connection_attempts:
            return "MQTT Failed (Max attempts)", "#FF4444"
        else:
            return "MQTT Disconnected", "#FFAA00"

    def close(self):
        if self.client is not None:
            try:
                self.client.loop_stop()
                self.client.disconnect()
                print("MQTT connection closed")
            except Exception as e:
                print(f"Error closing MQTT: {e}")

# =========================================================================
# 6) MAIN APP
# =========================================================================
class DrowsinessDetector(QMainWindow):
    def __init__(self):
        super().__init__()

        self.bus = UiBus()
         
        # Initialize MQTT with error handling
        try:
            self.mqtt = MqttService(MQTT_BROKER, MQTT_PORT, enabled=MQTT_ENABLED)
        except Exception as e:
            print(f"Failed to initialize MQTT service: {e}")
            self.mqtt = MqttService(MQTT_BROKER, MQTT_PORT, enabled=False)

        # NEW: Video source tracking
        self.video_source = None  # "webcam" or video file path
        self.is_video_file = False
        self.video_file_path = None

        self._init_state()
        self._load_models()
        self._setup_ui()
        self._wire_signals()
        
        # Update MQTT status in UI
        self._update_mqtt_status() 
        
        # Start MQTT status update timer  | her 5 saniye mqtt refresh eder
        self.mqtt_status_timer = threading.Timer(5.0, self._mqtt_status_update_loop)
        self.mqtt_status_timer.daemon = True
        self.mqtt_status_timer.start()

    def _mqtt_status_update_loop(self):
        """Periodically update MQTT status"""
        while True:
            self._update_mqtt_status()
            time.sleep(5.0)

    def _update_mqtt_status(self):
        """Update MQTT status in UI"""
        if hasattr(self, 'mqtt'):
            status_text, status_color = self.mqtt.get_status()
            self.bus.mqtt_status_ready.emit(status_text, status_color)

    # -------------------- STATE --------------------
    def _init_state(self):
        self.blinks = 0
        self.yawns = 0
        self.drowsy_minutes = 0

        self.eye_closure_duration = 0.0
        self.yawn_duration = 0.0
        self.last_frame_time = None

        self.eye_state = "OPEN"
        self.blink_start_time = None
        self.last_blink_duration = 0.0

        self.last_yawn_times = []

        self.face_detected = False
        self.face_clear = False
        self.face_forward = False

        self.state = DriverState.NORMAL
        self.drowsy_alert_latched = False
        self.drowsy_start_time = None

        self.frame_count = 0
        self.cached_face_box = None
        self.cached_face_ok = False

        # NEW: Head tilt tracking (falling asleep detection)
        self.head_tilt_left_duration = 0.0
        self.head_tilt_right_duration = 0.0
        self.head_drop_duration = 0.0
        self.head_tilt_alert_active = False
        self.current_head_tilt = "UPRIGHT"  # UPRIGHT, TILT_LEFT, TILT_RIGHT, DROP

    # -------------------- MODELS --------------------
    def _load_models(self):
        try:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            self.points_ids = [187, 411, 152, 68, 174, 399, 298]

            self.detect_eye = YOLO("runs/detect/eye_detect/weights/best.pt")
            self.detect_yawn = YOLO("runs/detect/yawn_detect/weights/best.pt")
            self.detect_face = YOLO("Models/yolov8n_face.pt")
            print("✓ All models loaded successfully")
        except Exception as e:
            print(f"✗ Error loading models: {e}")
            print("Please ensure all model files are present:")
            print("  - runs/detect/eye_detect/weights/best.pt")
            print("  - runs/detect/yawn_detect/weights/best.pt")
            print("  - yolov8n_face.pt")
            sys.exit(1)

    # -------------------- UI --------------------
    def _setup_ui(self):
        self.setWindowTitle("Driver Drowsiness Detection")
        self.setGeometry(100, 100, 1300, 750)
        self.setStyleSheet("background-color: #101820;")

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        left_panel = QVBoxLayout()
        main_layout.addLayout(left_panel, 1)

        self.lbl_mqtt_status = self._create_label("MQTT: Checking...", 12, "#888888")
        left_panel.addWidget(self.lbl_mqtt_status)

        # Separator
        separator = QLabel("─" * 30)
        separator.setStyleSheet("color: #444444;")
        left_panel.addWidget(separator)

        # NEW: Source selection controls
        source_label = QLabel("Video Source:")
        source_label.setFont(QFont("Arial", 14, QFont.Bold))
        source_label.setStyleSheet("color: #00FFA3; margin-bottom: 5px;")
        left_panel.addWidget(source_label)

        self.source_combo = QComboBox()
        self.source_combo.addItems(["Select Source...", "Webcam", "Video File"])
        self.source_combo.setFont(QFont("Arial", 12))
        self.source_combo.setStyleSheet(
            "background-color: #2a2a2a; color: white; padding: 8px; border-radius: 5px;"
        )
        self.source_combo.currentTextChanged.connect(self.on_source_changed)
        left_panel.addWidget(self.source_combo)

        self.btn_select_video = QPushButton("Browse Video File")
        self.btn_select_video.setFont(QFont("Arial", 12))
        self.btn_select_video.setStyleSheet(
            "background-color: #0066cc; color: white; padding: 8px; border-radius: 5px;"
        )
        self.btn_select_video.clicked.connect(self.browse_video_file)
        self.btn_select_video.setEnabled(False)
        left_panel.addWidget(self.btn_select_video)

        self.btn_start = QPushButton("START")
        self.btn_start.setFont(QFont("Arial", 14, QFont.Bold))
        self.btn_start.setStyleSheet(
            "background-color: #00AA44; color: white; padding: 10px; border-radius: 8px;"
        )
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_start.setEnabled(False)
        left_panel.addWidget(self.btn_start)

        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setFont(QFont("Arial", 14, QFont.Bold))
        self.btn_stop.setStyleSheet(
            "background-color: #CC6600; color: white; padding: 10px; border-radius: 8px;"
        )
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_stop.setEnabled(False)
        left_panel.addWidget(self.btn_stop)

        # Separator
        separator = QLabel("─" * 30)
        separator.setStyleSheet("color: #444444;")
        left_panel.addWidget(separator)

        # Stats labels
        self.lbl_direction = self._create_label("Direction: ---", 18, "#ffaa00")
        self.lbl_state = self._create_label("State: Normal", 20, "#00FF88")
        self.lbl_head_tilt = self._create_label("Head Position: Upright ✓", 16, "#00FF88")
        self.lbl_blinks = self._create_label("Blinks: 0", 16, "white")
        self.lbl_yawns = self._create_label("Yawns: 0", 16, "white")
        self.lbl_eye_close_time = self._create_label("Eye Closure: 0 sec", 16, "white")
        self.lbl_yawn_time = self._create_label("Yawn Duration: 0 sec", 16, "white")
        self.lbl_drowsy_time = self._create_label("Drowsy Minutes: 0", 16, "white")
        self.lbl_last_blink = self._create_label("Last Blink Duration: 0 sec", 16, "#00ffaa")

        self.btn_reset = QPushButton("RESET STATS & ALERT")
        self.btn_reset.setFont(QFont("Arial", 14, QFont.Bold))
        self.btn_reset.setStyleSheet(
            "background-color: #FF4444; color: white; padding: 10px; border-radius: 8px;"
        )
        self.btn_reset.clicked.connect(self.reset_all)

        for w in [
            self.lbl_direction, self.lbl_state, self.lbl_head_tilt, self.lbl_blinks, self.lbl_yawns,
            self.lbl_eye_close_time, self.lbl_yawn_time, self.lbl_drowsy_time,
            self.lbl_last_blink, self.btn_reset
        ]:
            left_panel.addWidget(w)

        left_panel.addStretch()

        # Video display
        self.video_label = QLabel("Select a video source to begin...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(900, 650)
        self.video_label.setStyleSheet(
            "border: 4px solid #00FFA3; border-radius: 12px; color: #00FFA3; font-size: 20pt;"
        )
        main_layout.addWidget(self.video_label, 2)

    def _create_label(self, text, font_size, color):
        lbl = QLabel(text)
        lbl.setFont(QFont("Arial", font_size))
        lbl.setStyleSheet(f"color: {color}; margin-bottom: 5px;")
        return lbl

    def _wire_signals(self): #front end ve backend baglama
        self.bus.frame_ready.connect(self._ui_show_frame)
        self.bus.stats_ready.connect(self._ui_update_stats)
        self.bus.state_ready.connect(self._ui_update_state)
        self.bus.direction_ready.connect(self._ui_update_direction)
        self.bus.video_ended.connect(self.on_video_ended)
        self.bus.head_tilt_ready.connect(self._ui_update_head_tilt)
        self.bus.mqtt_status_ready.connect(self._ui_update_mqtt_status)

    # -------------------- SOURCE SELECTION --------------------
    def on_source_changed(self, text):
        if text == "Webcam":
            self.video_source = "webcam"
            self.is_video_file = False
            self.btn_select_video.setEnabled(False)
            self.btn_start.setEnabled(True)
        elif text == "Video File":
            self.btn_select_video.setEnabled(True)
            self.btn_start.setEnabled(False)
            self.is_video_file = True
        else:
            self.btn_select_video.setEnabled(False)
            self.btn_start.setEnabled(False)

    def browse_video_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv);;All Files (*)"
        )
        
        if file_path:
            self.video_file_path = file_path
            self.video_source = file_path
            self.btn_start.setEnabled(True)
            self.video_label.setText(f"Ready to process:\n{file_path.split('/')[-1]}")
            print(f"Selected video: {file_path}")

    def start_detection(self):
        """Start the detection process"""
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.source_combo.setEnabled(False)
        self.btn_select_video.setEnabled(False)
        
        self._start_threads()

    def stop_detection(self):
        """Stop the detection process"""
        if hasattr(self, 'stop_event'):
            self.stop_event.set()
        
        if hasattr(self, 'cap') and self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
            self.cap = None
        
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.source_combo.setEnabled(True)
        
        if self.is_video_file:
            self.btn_select_video.setEnabled(True)
        
        self.video_label.setText("Detection stopped.\nSelect source to restart.")

    def on_video_ended(self):
        """Handle video file ending"""
        print("Video file ended")
        self.stop_detection()
        self.video_label.setText("Video processing complete!\nSelect another source to continue.")

    # -------------------- THREADS --------------------
    def _start_threads(self):
        # Open video source (webcam or file)
        if self.video_source == "webcam":
            self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print("Error: Could not open video source.")
            self.video_label.setText("Error: Could not open video source!")
            self.stop_detection()
            return

        # Get video properties for file playback
        if self.is_video_file:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.frame_delay = 1.0 / fps if fps > 0 else 0.033
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Video FPS: {fps}, Total frames: {total_frames}")
        else:
            self.frame_delay = 0.001

        self.frame_queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self.stop_event = threading.Event()

        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

    def _capture_loop(self):
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            
            if not ret:
                if self.is_video_file:
                    # Video file ended
                    print("Video file ended in capture loop")
                    self.bus.video_ended.emit()
                    break
                else:
                    # Webcam error - retry
                    time.sleep(0.01)
                    continue

            # Drop frames if queue full
            if self.frame_queue.full():
                try:
                    _ = self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

            # Control playback speed for video files
            time.sleep(self.frame_delay)

    def _process_loop(self):
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1)
            except queue.Empty:
                continue

            self._analyze_frame(frame)

    # =========================================================================
    # CORE LOGIC
    # =========================================================================
    def reset_all(self):
        self._init_state()
        self._set_state(DriverState.RESET)
        self.bus.direction_ready.emit("Direction: ---", "#ffaa00")
        self.bus.state_ready.emit("State: Normal", "#00FF88")
        self.bus.head_tilt_ready.emit("Head Position: Upright ✓", "#00FF88")
        self.bus.stats_ready.emit(self._collect_stats())
        print("RESET done")

    def _analyze_frame(self, frame):
        self.frame_count += 1
        h, w = frame.shape[:2]
        now = time.time()

        if self.last_frame_time is None:
            dt = 0.0
        else:
            dt = max(0.0, now - self.last_frame_time)
        self.last_frame_time = now

        self.face_detected = False
        self.face_clear = False
        self.face_forward = False

        # Face detection | her 5 framede tespit yapiyor
        if (self.frame_count % FACE_DETECT_EVERY_N_FRAMES) == 0 or self.cached_face_box is None:
            face_results = self.detect_face(frame, verbose=False)
            boxes = face_results[0].boxes

            if len(boxes) == 0:
                self.cached_face_box = None
                self.cached_face_ok = False
            else: #büyük güven skor sahibi yüz alma
                best = None
                best_conf = -1.0
                for b in boxes:
                    c = float(b.conf[0])
                    if c > best_conf:
                        best_conf = c
                        best = b
                x1, y1, x2, y2 = map(int, best.xyxy[0])
                self.cached_face_box = (x1, y1, x2, y2, best_conf)
                self.cached_face_ok = (best_conf >= FACE_CONF_MIN)

        if self.cached_face_box is None:
            self.bus.direction_ready.emit("Direction: No Face", "#ffaa00")
            self._handle_no_face()
            self._emit_frame_and_stats(frame)
            return

        x1, y1, x2, y2, conf = self.cached_face_box
        self.face_detected = True

        if conf < FACE_CONF_MIN:
            self.bus.direction_ready.emit("Direction: Face Not Clear", "#ffaa00")
            self.face_clear = False
            self._handle_no_face()
            self._emit_frame_and_stats(frame)
            return

        self.face_clear = True

        # Side orientation check
        face_w = max(1, x2 - x1) # yuz boyutlari
        face_h = max(1, y2 - y1)
        aspect_ratio = face_w / face_h #yuz egimi

        if aspect_ratio < SIDE_ASPECT_RATIO_MIN:
            self.bus.direction_ready.emit("Direction: Not Forward (Side)", "#ffaa00")
            self.face_forward = False
            self._handle_distracted()
            self._emit_frame_and_stats(frame)
            return

        # MediaPipe processing
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            self.bus.direction_ready.emit("Direction: Face Detected", "#00aaff")
            self.face_forward = False
            self._handle_distracted()
            self._emit_frame_and_stats(frame)
            return

        landmarks = result.multi_face_landmarks[0]
        pitch, roll = get_head_pose(landmarks, w, h)

        # Check for head tilt/drop (drowsiness indicators - falling asleep)
        head_tilt_detected = False
        head_tilt = "UPRIGHT"
        
        # Roll: negative = tilt left, positive = tilt right
        # Pitch: positive = head drops down
        
        if abs(roll) > HEAD_TILT_LEFT_THRESHOLD and roll < 0:
            # Head tilting to the left (falling asleep)
            head_tilt = "TILT_LEFT"
            head_tilt_detected = True
            self.head_tilt_left_duration += dt
            self.head_tilt_right_duration = max(0.0, self.head_tilt_right_duration - dt * 2.0)
            self.head_drop_duration = max(0.0, self.head_drop_duration - dt * 2.0)
        elif abs(roll) > HEAD_TILT_RIGHT_THRESHOLD and roll > 0:
            # Head tilting to the right (falling asleep)
            head_tilt = "TILT_RIGHT"
            head_tilt_detected = True
            self.head_tilt_right_duration += dt
            self.head_tilt_left_duration = max(0.0, self.head_tilt_left_duration - dt * 2.0)
            self.head_drop_duration = max(0.0, self.head_drop_duration - dt * 2.0)
        elif pitch > HEAD_DROP_THRESHOLD:
            # Head dropping forward/down (falling asleep)
            head_tilt = "DROP"
            head_tilt_detected = True
            self.head_drop_duration += dt
            self.head_tilt_left_duration = max(0.0, self.head_tilt_left_duration - dt * 2.0)
            self.head_tilt_right_duration = max(0.0, self.head_tilt_right_duration - dt * 2.0)
        else:
            # Head is upright - decay all tilt durations
            self.head_tilt_left_duration = max(0.0, self.head_tilt_left_duration - dt * 2.0)
            self.head_tilt_right_duration = max(0.0, self.head_tilt_right_duration - dt * 2.0)
            self.head_drop_duration = max(0.0, self.head_drop_duration - dt * 2.0)
        
        self.current_head_tilt = head_tilt
        
        # Check if any head tilt exceeds threshold (indicates falling asleep)
        max_head_tilt = max(self.head_tilt_left_duration, self.head_tilt_right_duration, self.head_drop_duration)
        
        if max_head_tilt >= HEAD_TILT_DURATION_THRESHOLD:
            if not self.head_tilt_alert_active:
                self.head_tilt_alert_active = True
                print(f"HEAD TILT ALERT (FALLING ASLEEP): {head_tilt} for {max_head_tilt:.1f}s")
            self._handle_head_tilt_alert(head_tilt, max_head_tilt)
        else:
            # Head returned to upright - clear alert
            if self.head_tilt_alert_active:
                self.head_tilt_alert_active = False
                print("Head tilt alert cleared - head returned to upright position")
                # Return to appropriate state (NORMAL or keep DROWSY if that's latched)
                if not self.drowsy_alert_latched:
                    self._set_state(DriverState.NORMAL)
        
        # Update head tilt UI
        if head_tilt_detected:
            tilt_dur = max(self.head_tilt_left_duration, self.head_tilt_right_duration, self.head_drop_duration)
            if tilt_dur >= HEAD_TILT_DURATION_THRESHOLD:
                color = "#FF4444"  # Red - critical (falling asleep)
                tilt_text = "Tilted Left" if head_tilt == "TILT_LEFT" else "Tilted Right" if head_tilt == "TILT_RIGHT" else "Head Dropped"
                self.bus.head_tilt_ready.emit(
                    f"Head Position: {tilt_text} ({tilt_dur:.1f}s) ⚠️ ASLEEP", 
                    color
                )
                self._set_state(DriverState.HEAD_TILT)
            else:
                color = "#FFD700"  # Gold - warning
                tilt_text = "Tilting Left" if head_tilt == "TILT_LEFT" else "Tilting Right" if head_tilt == "TILT_RIGHT" else "Dropping"
                self.bus.head_tilt_ready.emit(
                    f"Head Position: {tilt_text} ({tilt_dur:.1f}s)", 
                    color
                )
        else:
            self.bus.head_tilt_ready.emit("Head Position: Upright ✓", "#00FF88")

        # Original pitch check for forward/not forward (keeping for compatibility)
        if abs(pitch) > PITCH_MAX_ABS_DEG:
            self.bus.direction_ready.emit("Direction: Not Forward (Pitch)", "#ffaa00")
            self.face_forward = False
            self._handle_distracted()
            self._emit_frame_and_stats(frame)
            return

        self.face_forward = True
        self.bus.direction_ready.emit("Direction: Forward", "#00FF88")

        # ROI extraction  | güz ve ağız koordinatlari , 
        pts = []
        for pid in self.points_ids:
            px = int(landmarks.landmark[pid].x * w)
            py = int(landmarks.landmark[pid].y * h)
            pts.append((px, py))

        (mx1, my1) = pts[0]
        (mx2, _) = pts[1]
        (_, my3) = pts[2]
        mouth_roi = safe_crop(frame, mx1 - 20, my1 - 10, mx2 + 20, my3 + 10)

        (rx4, ry4) = pts[3]
        (rx5, ry5) = pts[4]
        right_eye_roi = safe_crop(frame, rx4, ry4, rx5, ry5)

        lx_min = min(pts[5][0], pts[6][0])
        ly_min = min(pts[5][1], pts[6][1])
        lx_max = max(pts[5][0], pts[6][0])
        ly_max = max(pts[5][1], pts[6][1])
        left_eye_roi = safe_crop(frame, lx_min, ly_min, lx_max, ly_max)

        # Eye state detection
        left_state = self.predict_eye(left_eye_roi)
        right_state = self.predict_eye(right_eye_roi)

        # Blink FSM | Kirpma hesabi
        if left_state == "Closed" and right_state == "Closed":
            if self.eye_state == "OPEN":
                self.eye_state = "CLOSED"
                self.blink_start_time = now
        else:
            if self.eye_state == "CLOSED" and self.blink_start_time is not None:
                blink_dur = now - self.blink_start_time
                self.last_blink_duration = round(blink_dur, 3)

                if blink_dur <= BLINK_MAX_SEC: 
                    self.blinks += 1

            self.eye_state = "OPEN"
            self.blink_start_time = None

        # Yawn detection
        yawn_state = "No Yawn"
        if mouth_roi is not None:
            mh, mw = mouth_roi.shape[:2]
            if mh >= 20 and mw >= 40 and not (left_state == "Closed" and right_state == "Closed"):
                yawn_state = self.predict_yawn(mouth_roi)

        # Update timers
        if left_state == "Closed" and right_state == "Closed":
            self.eye_closure_duration += dt
        else:
            self.eye_closure_duration = max(0.0, self.eye_closure_duration - dt * EYE_OPEN_RECOVERY_FACTOR)

        if yawn_state == "Yawn":
            self.yawn_duration += dt
            if len(self.last_yawn_times) == 0 or (now - self.last_yawn_times[-1]) > 0.8:
                self.yawns += 1
                self.last_yawn_times.append(now)
        else:
            self.yawn_duration = max(0.0, self.yawn_duration - dt * 2.0)

        self.last_yawn_times = [t for t in self.last_yawn_times if (now - t) < DROWSINESS_WINDOW_YAWNS_SEC]
        too_many_yawns = (len(self.last_yawn_times) >= DROWSINESS_THRESHOLD_YAWNS)
        long_eye_closed = (self.eye_closure_duration >= DROWSINESS_EYE_CLOSURE_SEC)

        
        if too_many_yawns or long_eye_closed:
            self._handle_drowsy(now)
        elif self.head_tilt_alert_active:
            # Head tilt alert is active, state already set in _handle_head_tilt_alert
            pass
        else:
            # Only return to NORMAL if no alerts are active
            if not self.drowsy_alert_latched:
                self._set_state(DriverState.NORMAL)

        if self.drowsy_alert_latched and self.drowsy_start_time is not None:
            self.drowsy_minutes = int((now - self.drowsy_start_time) / 60.0)

        self._emit_frame_and_stats(frame)

    def _handle_head_tilt_alert(self, tilt_type, duration):
        if self.drowsy_alert_latched:
            self.bus.state_ready.emit("State: DROWSY!", "#FF4444")
            return
        
        # Set HEAD_TILT state (indicates driver is falling asleep)
        self._set_state(DriverState.HEAD_TILT)

    def _handle_no_face(self):
        if self.drowsy_alert_latched:
            self.bus.state_ready.emit("State: DROWSY!", "#FF4444")
            return
        self._set_state(DriverState.NO_FACE)

    def _handle_distracted(self):
        if self.drowsy_alert_latched:
            self.bus.state_ready.emit("State: DROWSY!", "#FF4444")
            return

    def _handle_drowsy(self, now):
        if not self.drowsy_alert_latched:
            self.drowsy_alert_latched = True
            self.drowsy_start_time = now
            self._set_state(DriverState.DROWSY)
            print("DROWSY latched!")
        else:
            self._set_state(DriverState.DROWSY)

    def _set_state(self, new_state: DriverState):
        if self.state != new_state:
            self.state = new_state
            # Safely publish MQTT message - won't crash if MQTT fails
            if hasattr(self, 'mqtt'):
                self.mqtt.publish_state(MQTT_TOPIC, new_state.value)

        if new_state == DriverState.NORMAL:
            self.bus.state_ready.emit("State: Normal", "#00FF88")
        elif new_state == DriverState.DROWSY:
            self.bus.state_ready.emit("State: DROWSY!", "#FF4444")
        elif new_state == DriverState.NO_FACE:
            self.bus.state_ready.emit("State: No Face!", "#FFAA00")
        elif new_state == DriverState.DISTRACTED:
            self.bus.state_ready.emit("State: Face Not Forward", "#00AAFF")
        elif new_state == DriverState.HEAD_TILT:
            self.bus.state_ready.emit("State: FALLING ASLEEP!", "#FF4444")

    def _collect_stats(self):
        return {
            "blinks": self.blinks,
            "yawns": self.yawns,
            "eye_closure": round(self.eye_closure_duration, 2),
            "yawn_duration": round(self.yawn_duration, 2),
            "drowsy_minutes": self.drowsy_minutes,
            "last_blink": self.last_blink_duration
        }

    def _emit_frame_and_stats(self, frame):
        self.bus.stats_ready.emit(self._collect_stats())
        self.bus.frame_ready.emit(frame)

    def predict_eye(self, roi):
        if roi is None or roi.size == 0:
            return "Unknown"
        if roi.shape[0] < 10 or roi.shape[1] < 10:
            return "Unknown"

        try:
            results = self.detect_eye.predict(roi, verbose=False)
            if len(results[0].boxes) == 0:
                return "Unknown"
            cls = int(results[0].boxes.cls[0])
            return "Open" if cls == 0 else "Closed"
        except Exception:
            return "Unknown"

    def predict_yawn(self, roi):
        if roi is None or roi.size == 0:
            return "No Yawn"

        try:
            results = self.detect_yawn.predict(roi, verbose=False)
            boxes = results[0].boxes
            if len(boxes) == 0:
                return "No Yawn"

            cls = int(boxes.cls[0])
            conf = float(boxes.conf[0])
            if conf < YAWN_CONF_MIN:
                return "No Yawn"

            return "Yawn" if cls == 0 else "No Yawn"
        except Exception:
            return "No Yawn"

    # UI SLOTS
    def _ui_show_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_image = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format_RGB888
        )
        pixmap = QPixmap.fromImage(qt_image).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio
        )
        self.video_label.setPixmap(pixmap)

    def _ui_update_stats(self, s: dict):
        self.lbl_blinks.setText(f"Blinks: {s['blinks']}")
        self.lbl_yawns.setText(f"Yawns: {s['yawns']}")
        self.lbl_eye_close_time.setText(f"Eye Closure: {s['eye_closure']} sec")
        self.lbl_yawn_time.setText(f"Yawn Duration: {s['yawn_duration']} sec")
        self.lbl_drowsy_time.setText(f"Drowsy Minutes: {s['drowsy_minutes']}")
        self.lbl_last_blink.setText(f"Last Blink Duration: {s['last_blink']} sec")

    def _ui_update_state(self, text, color):
        self.lbl_state.setText(text)
        self.lbl_state.setStyleSheet(f"color: {color}; margin-bottom: 5px;")

    def _ui_update_direction(self, text, color):
        self.lbl_direction.setText(text)
        self.lbl_direction.setStyleSheet(f"color: {color}; margin-bottom: 5px;")

    def _ui_update_head_tilt(self, text, color):
        self.lbl_head_tilt.setText(text)
        self.lbl_head_tilt.setStyleSheet(f"color: {color}; margin-bottom: 5px;")

    def _ui_update_mqtt_status(self, text, color):
        self.lbl_mqtt_status.setText(text)
        self.lbl_mqtt_status.setStyleSheet(f"color: {color}; margin-bottom: 5px;")

    def closeEvent(self, event):
        self.stop_detection()
        if hasattr(self, 'mqtt'):
            self.mqtt.close()
        event.accept()

# =========================================================================
# MAIN
# =========================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DrowsinessDetector()
    win.show()
    sys.exit(app.exec_())