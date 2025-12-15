# save as drowsy_monitor_with_metrics.py
import cv2
import mediapipe as mp
import time
import math
import threading
import csv
import sys
from collections import deque

# winsound fallback
try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------- Configuration ----------------
DEFAULT_SLEEP_THRESHOLD = 2.0          # seconds -> ground truth label threshold
DEFAULT_CLOSED_RATIO_THRESHOLD = 0.11  # default EAR-like threshold (can calibrate)
MIN_CLOSED_FRAMES = 2                  # require closed for at least this many frames to start timer
SLIDING_WINDOW_SIZE = 50               # last N closure events for real-time metrics
MODEL_PATH = "face_landmarker.task"    # ensure this exists

# ---------------- State & Logs ----------------
CLOSED_RATIO_THRESHOLD = DEFAULT_CLOSED_RATIO_THRESHOLD
SLEEP_THRESHOLD = DEFAULT_SLEEP_THRESHOLD

eye_closed = False
eye_closed_start = None
closed_frame_count = 0
driver_condition = "Awake"
predicted_at_event = None
alarm_active = False

# blink counters
blink_count = 0
window_start = time.time()
display_blink_count = 0

# logs
condition_log = []
closure_durations = []
blink_log = []
metric_log = []
event_log = []

# sliding events for metrics
sliding_events = deque(maxlen=SLIDING_WINDOW_SIZE)

# mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
detection_result = None

# ---------------- Helpers ----------------
def _dist(p1, p2, w, h):
    x1, y1 = p1.x * w, p1.y * h
    x2, y2 = p2.x * w, p2.y * h
    return math.hypot(x2 - x1, y2 - y1)

def check_eye_closed(landmarks, w, h):
    def dist(i, j): return _dist(landmarks[i], landmarks[j], w, h)
    # left
    left_top_ids = [159, 160, 161]
    left_bottom_ids = [145, 144, 163]
    left_outer, left_inner = 33, 133
    left_verticals = [dist(t, b) for t,b in zip(left_top_ids, left_bottom_ids)]
    left_avg_vertical = sum(left_verticals)/len(left_verticals)
    left_width = dist(left_outer, left_inner)
    left_ratio = left_avg_vertical / left_width if left_width>0 else 0
    # right
    right_top_ids = [386, 387, 388]
    right_bottom_ids = [374, 373, 390]
    right_outer, right_inner = 362, 263
    right_verticals = [dist(t, b) for t,b in zip(right_top_ids, right_bottom_ids)]
    right_avg_vertical = sum(right_verticals)/len(right_verticals)
    right_width = dist(right_outer, right_inner)
    right_ratio = right_avg_vertical / right_width if right_width>0 else 0
    return left_ratio < CLOSED_RATIO_THRESHOLD and right_ratio < CLOSED_RATIO_THRESHOLD, (left_ratio, right_ratio)

def alarm_loop():
    while alarm_active:
        if _HAS_WINSOUND:
            try:
                winsound.Beep(1000, 300)
            except Exception:
                sys.stdout.write('\a'); sys.stdout.flush()
        else:
            sys.stdout.write('\a'); sys.stdout.flush()
        time.sleep(0.3)

def start_alarm():
    global alarm_active
    if not alarm_active:
        alarm_active = True
        threading.Thread(target=alarm_loop, daemon=True).start()

def stop_alarm():
    global alarm_active
    alarm_active = False

def classify_condition(duration):
    return "Sleep" if duration > SLEEP_THRESHOLD else "Awake"

# ---------------- Real-time metrics ----------------
def compute_sliding_metrics():
    sTP = sFP = sFN = sTN = 0
    for actual, predicted in sliding_events:
        if actual == "Sleep" and predicted == "Sleep": sTP += 1
        elif actual == "Awake" and predicted == "Sleep": sFP += 1
        elif actual == "Sleep" and predicted == "Awake": sFN += 1
        elif actual == "Awake" and predicted == "Awake": sTN += 1
    total = sTP + sFP + sFN + sTN
    acc = (sTP + sTN) / total if total>0 else 0
    prec = sTP / (sTP + sFP) if (sTP + sFP)>0 else 0
    rec = sTP / (sTP + sFN) if (sTP + sFN)>0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec)>0 else 0
    return sTP, sFP, sFN, sTN, acc, prec, rec, f1

def update_metrics(actual, predicted):
    sliding_events.append((actual, predicted))
    sTP, sFP, sFN, sTN, acc, prec, rec, f1 = compute_sliding_metrics()
    metric_log.append((time.time(), acc, prec, rec, f1))
    # Print real-time metrics to serial monitor
    print(f"Metrics -> TP:{sTP} FP:{sFP} FN:{sFN} TN:{sTN} | Acc:{acc:.2f} Prec:{prec:.2f} Rec:{rec:.2f} F1:{f1:.2f}")

# ---------------- Drawing & detection ----------------
def draw_and_detect(frame, detection_result):
    global eye_closed, eye_closed_start, driver_condition, predicted_at_event
    global closed_frame_count, blink_count, window_start, display_blink_count
    global condition_log, closure_durations, blink_log, event_log

    h, w = frame.shape[:2]
    face_landmarks_list = detection_result.face_landmarks
    if not face_landmarks_list:
        cv2.putText(frame, "Driver Not Found", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        return frame

    for face_landmarks in face_landmarks_list:
        closed, ratios = check_eye_closed(face_landmarks, w, h)
        if closed:
            closed_frame_count += 1
        else:
            closed_frame_count = 0

        if closed and closed_frame_count >= MIN_CLOSED_FRAMES:
            if not eye_closed:
                eye_closed = True
                eye_closed_start = time.time()
                predicted_at_event = driver_condition
            else:
                duration = time.time() - eye_closed_start
                if duration > SLEEP_THRESHOLD and driver_condition != "Sleep":
                    driver_condition = "Sleep"
                    predicted_at_event = "Sleep"
                    start_alarm()
        else:
            if eye_closed:
                duration = time.time() - eye_closed_start if eye_closed_start else 0.0
                closure_durations.append(duration)
                blink_log.append(time.time())
                blink_count += 1

                actual = classify_condition(duration)
                predicted = predicted_at_event if predicted_at_event else driver_condition
                update_metrics(actual, predicted)
                event_log.append((time.time(), actual, predicted, duration))
                condition_log.append((time.time(), actual))

                eye_closed = False
                eye_closed_start = None
                predicted_at_event = None
                stop_alarm()
            else:
                stop_alarm()

        # draw eye mesh
        for connections in [mp_face_mesh.FACEMESH_LEFT_EYE, mp_face_mesh.FACEMESH_RIGHT_EYE]:
            for start, end in connections:
                p1 = face_landmarks[start]; p2 = face_landmarks[end]
                cv2.line(frame, (int(p1.x*w), int(p1.y*h)), (int(p2.x*w), int(p2.y*h)), (0,255,0), 1)

    # blink count per 30s
    elapsed = time.time() - window_start
    if elapsed >= 30:
        display_blink_count = blink_count
        blink_count = 0
        window_start = time.time()

    # overlay info
    cv2.putText(frame, f"Cond: {driver_condition}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255),2)
    cv2.putText(frame, f"Blinks(30s): {display_blink_count}", (10,55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)
    eye_state = "Closed" if eye_closed else "Open"
    cv2.putText(frame, f"Eye: {eye_state}", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)

    return frame

# media pipe callback
def print_result(result: vision.FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result

# ---------------- CSV Logging ----------------
def save_csvs():
    try:
        with open("metrics_log.csv","w",newline="") as f:
            w = csv.writer(f); w.writerow(["timestamp","accuracy","precision","recall","f1"])
            for row in metric_log: w.writerow(row)
        with open("events.csv","w",newline="") as f:
            w = csv.writer(f); w.writerow(["timestamp","actual","predicted","duration"])
            for r in event_log: w.writerow(r)
        with open("closure_durations.csv","w",newline="") as f:
            w = csv.writer(f); w.writerow(["duration_seconds"])
            for d in closure_durations: w.writerow([d])
        with open("condition_log.csv","w",newline="") as f:
            w = csv.writer(f); w.writerow(["timestamp","condition"])
            for t,c in condition_log: w.writerow([t,c])
        print("CSV exports saved.")
    except Exception as e:
        print("Failed to save CSVs:", e)

# ---------------- Calibration ----------------
def calibrate_from_camera(landmarker, cap, seconds=5):
    print(f"Starting calibration for {seconds}s. Keep eyes open and look at the camera.")
    start = time.time()
    ratios = []
    while time.time() - start < seconds:
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(time.time()*1000)
        landmarker.detect_async(mp_image, ts)
        if detection_result and detection_result.face_landmarks:
            face = detection_result.face_landmarks[0]
            def dist(i,j): return _dist(face[i], face[j], frame.shape[1], frame.shape[0])
            left_avg_vertical = sum([dist(t,b) for t,b in zip([159,160,161],[145,144,163])])/3
            left_width = dist(33,133)
            right_avg_vertical = sum([dist(t,b) for t,b in zip([386,387,388],[374,373,390])])/3
            right_width = dist(362,263)
            if left_width>0 and right_width>0:
                ratios.append( (left_avg_vertical/left_width + right_avg_vertical/right_width)/2 )
        cv2.imshow("Calibration (press q to stop)", frame)
        if cv2.waitKey(1)&0xFF == ord('q'):
            break
    if ratios:
        open_ratio = sum(ratios)/len(ratios)
        global CLOSED_RATIO_THRESHOLD
        CLOSED_RATIO_THRESHOLD = max( open_ratio * 0.45, 0.06 )
        print(f"Calibration complete. Open_ratio={open_ratio:.3f}, new CLOSED_RATIO_THRESHOLD={CLOSED_RATIO_THRESHOLD:.3f}")
    else:
        print("Calibration failed or no face detected. Using default threshold.")

# ---------------- Main ----------------
def main():
    global detection_result, display_blink_count, CLOSED_RATIO_THRESHOLD

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=print_result
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(0)
        print("Press 'c' to calibrate (5s), 'q' to quit.")
        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            frame = cv2.flip(frame,1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.time()*1000)
            landmarker.detect_async(mp_image, ts)

            if detection_result:
                frame = draw_and_detect(frame, detection_result)

            cv2.imshow("Drowsy Monitor (press c to calibrate, q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key == ord('c'): calibrate_from_camera(landmarker, cap, seconds=5)

        cap.release()
        cv2.destroyAllWindows()
        stop_alarm()

        print("\n--- Summary ---")
        print(f"Total closures recorded: {len(closure_durations)}")
        if closure_durations:
            print(f"Avg closure duration: {sum(closure_durations)/len(closure_durations):.2f}s")

        save_csvs()

if __name__ == "__main__":
    main()
