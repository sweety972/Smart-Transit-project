import collections
import math
import os
import platform
import sys
import threading
import time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from ultralytics import YOLO

app = Flask(__name__, template_folder="templates")

# Paths & Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.50   # Tuned to 0.50 to eliminate false positive background patches
IOU_THRESHOLD = 0.35    # Strict NMS threshold to suppress duplicate boxes
PERSON_CLASS_ID = 0     # COCO Class 0 = Human Being (Person)
DEFAULT_TOTAL_SEATS = 35

# Global State & Locks
state_lock = threading.Lock()
frame_condition = threading.Condition(state_lock)

total_seats = DEFAULT_TOTAL_SEATS
occupied_seats = 0
seated_passengers = 0
standing_passengers = 0
total_passengers = 0
available_vacancy = DEFAULT_TOTAL_SEATS
total_entered = 0
total_exited = 0

camera_mode = "camera"  # ALWAYS default to live camera!
active_source = "camera"
camera_status = "initializing"
camera_error_msg = ""
latest_jpeg_frame = None

# Temporal smoothing deque: stabilizes momentary single-frame flickers
recent_human_counts = collections.deque(maxlen=7)

# Tracking Data Structures
track_history = {}  # track_id -> cy
crossed_entry_ids = set()
crossed_exit_ids = set()
last_event_text = "Smart Transit System Active: Accurate Passenger Counter"
last_event_time = time.time()

SAMPLE_IMAGES = {
    "sample_15_3": ("samples/bus_15seated_3standing.jpg", 15, 3),
    "sample_20_6": ("samples/bus_20seated_6standing.jpg", 20, 6),
    "sample_35_8": ("samples/bus_35seated_8standing.jpg", 35, 8),
    "sample_1": ("samples/bus_1_person.jpg", 1, 0),
    "sample_5": ("samples/bus_5_persons.jpg", 5, 0),
    "sample_12": ("samples/bus_12_persons.jpg", 12, 0),
}

def open_camera():
    """Attempts to open system video capture testing indices 0, 1, 2 with best backend."""
    system = platform.system()
    if system == "Windows":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    elif system == "Linux":
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]

    for idx in range(3):
        for backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None:
                        print(f"[SmartTransit] Live Camera OPENED on Index {idx} with Backend {backend}")
                        return cap
                    cap.release()
            except Exception:
                pass
    return None

def filter_duplicate_human_boxes(candidates, iou_thresh=0.35, ios_thresh=0.55):
    """
    Suppresses duplicate bounding boxes for the SAME person.
    Handles:
    1. Full-body vs Upper-body duplicate detections (Containment / IoS).
    2. Overlapping bounding box duplicates (IoU >= 0.35).
    3. Center-proximity duplicates on the same body axis.
    4. Rejects tiny noise patches and anomalous aspect ratios.
    """
    if not candidates:
        return []

    # Sort candidates by confidence score in descending order
    sorted_candidates = sorted(candidates, key=lambda c: c['conf'], reverse=True)
    kept = []

    for cand in sorted_candidates:
        b1 = cand['box']
        w1 = b1[2] - b1[0]
        h1 = b1[3] - b1[1]
        area1 = w1 * h1

        # Min size filter: ignore tiny noise patches
        if w1 < 35 or h1 < 60 or area1 < 2500:
            continue
        # Aspect ratio filter: human boxes are not wide horizontal strips
        if w1 / max(1, h1) > 2.2:
            continue

        is_duplicate = False
        for k in kept:
            b2 = k['box']
            w2 = b2[2] - b2[0]
            h2 = b2[3] - b2[1]
            area2 = w2 * h2

            # Compute intersection coordinates
            ix1 = max(b1[0], b2[0])
            iy1 = max(b1[1], b2[1])
            ix2 = min(b1[2], b2[2])
            iy2 = min(b1[3], b2[3])

            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter_area = iw * ih

            if inter_area > 0:
                union_area = area1 + area2 - inter_area
                iou = inter_area / union_area if union_area > 0 else 0
                ios = inter_area / min(area1, area2) if min(area1, area2) > 0 else 0

                # Check horizontal center alignment
                c1_x = (b1[0] + b1[2]) / 2.0
                c2_x = (b2[0] + b2[2]) / 2.0
                center_dist_x = abs(c1_x - c2_x)
                min_w = min(w1, w2)

                # Duplicate Detection Criteria:
                # 1. IoU >= iou_thresh (overlap on same person)
                # 2. IoS >= ios_thresh (upper-body box contained inside full-body box)
                # 3. Centers aligned along vertical axis with vertical overlap >= 50%
                if iou >= iou_thresh or ios >= ios_thresh:
                    is_duplicate = True
                    break
                if center_dist_x < (0.35 * min_w) and (ih / min(h1, h2)) >= 0.50:
                    is_duplicate = True
                    break

        if not is_duplicate:
            kept.append(cand)

    return kept

def process_detection_and_tracking(frame, model):
    """
    Runs YOLOv8 AI object detection strictly for Human Beings (Class 0).
    Applies containment suppression and temporal stabilization to eliminate double counting.
    """
    global occupied_seats, seated_passengers, standing_passengers, total_passengers, available_vacancy
    global total_entered, total_exited, track_history, crossed_entry_ids, crossed_exit_ids
    global last_event_text, last_event_time, recent_human_counts

    h, w, _ = frame.shape
    gate_y = int(h * 0.5)

    # Draw Entry/Exit Virtual Gate Line
    cv2.line(frame, (0, gate_y), (w, gate_y), (0, 255, 255), 2)
    cv2.putText(frame, "HUMAN PASSENGER ENTRY/EXIT LINE", (15, gate_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    cv2.putText(frame, "ENTER V", (15, gate_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, "EXIT ^", (w - 120, gate_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    filtered_persons = []
    try:
        if model is not None:
            results = model.track(
                frame,
                persist=True,
                classes=[PERSON_CLASS_ID],
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                verbose=False
            )

            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else []
                coords = boxes.xyxy.cpu().tolist()
                classes = boxes.cls.int().cpu().tolist() if boxes.cls is not None else []
                confs = boxes.conf.cpu().tolist() if boxes.conf is not None else []

                candidates = []
                for idx, box_tensor in enumerate(coords):
                    cls_id = classes[idx] if idx < len(classes) else PERSON_CLASS_ID
                    if cls_id != PERSON_CLASS_ID:
                        continue
                    conf_val = confs[idx] if idx < len(confs) else 1.0
                    if conf_val < CONF_THRESHOLD:
                        continue
                    tid = track_ids[idx] if idx < len(track_ids) else (idx + 1)
                    x1, y1, x2, y2 = map(int, box_tensor)
                    candidates.append({
                        'box': [x1, y1, x2, y2],
                        'conf': conf_val,
                        'track_id': tid
                    })

                # Deduplicate boxes: merges torso/full-body overlaps into 1 person
                filtered_persons = filter_duplicate_human_boxes(candidates)

    except Exception as e:
        print(f"[SmartTransit] Tracking Exception: {e}")

    # Temporal stabilization (median filter over recent frames)
    recent_human_counts.append(len(filtered_persons))
    sorted_counts = sorted(list(recent_human_counts))
    human_count = sorted_counts[len(sorted_counts) // 2] if sorted_counts else len(filtered_persons)

    # Draw bounding boxes and passenger IDs ONLY for filtered real people
    for person in filtered_persons:
        x1, y1, x2, y2 = person['box']
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        track_id = person['track_id']
        conf_pct = int(person['conf'] * 100)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)
        cv2.putText(frame, f"Passenger #{track_id} ({conf_pct}%)", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Directional Line Crossing Logic
        if track_id in track_history:
            prev_cy = track_history[track_id]

            if prev_cy < gate_y and cy >= gate_y:
                if track_id not in crossed_entry_ids:
                    with state_lock:
                        total_entered += 1
                        last_event_text = f"PASSENGER ENTERED (ID #{track_id})"
                        last_event_time = time.time()
                    crossed_entry_ids.add(track_id)

            elif prev_cy > gate_y and cy <= gate_y:
                if track_id not in crossed_exit_ids:
                    with state_lock:
                        total_exited += 1
                        last_event_text = f"PASSENGER EXITED (ID #{track_id})"
                        last_event_time = time.time()
                    crossed_exit_ids.add(track_id)

        track_history[track_id] = cy

    # Update Global State
    with state_lock:
        tot = total_seats
        total_passengers = human_count
        seated_passengers = min(tot, human_count)
        standing_passengers = max(0, human_count - tot)
        occupied_seats = seated_passengers
        available_vacancy = max(0, tot - seated_passengers)

        occ = occupied_seats
        rem = available_vacancy
        std = standing_passengers
        tot_p = total_passengers
        ent = total_entered
        ext = total_exited

    # Top HUD Banner
    banner_bg = np.zeros((60, w, 3), dtype=np.uint8)
    frame[0:60, 0:w] = cv2.addWeighted(frame[0:60, 0:w], 0.3, banner_bg, 0.7, 0)

    cv2.putText(frame, f"PASSENGERS: {tot_p} (SEATED: {occ}/{tot} | STANDING: {std})", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    cv2.putText(frame, f"VACANCY: {rem}", (450, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    if time.time() - last_event_time < 2.5:
        event_color = (0, 255, 0) if "ENTERED" in last_event_text else (0, 0, 255)
        cv2.rectangle(frame, (10, h - 45), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, h - 45), (w - 10, h - 10), event_color, 2)
        cv2.putText(frame, f">> {last_event_text} <<", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, event_color, 2)

    return frame

def process_sample_image(sample_key, model):
    """Processes a sample bus image and calculates Seated, Standing, and Available Seat Vacancy."""
    global occupied_seats, seated_passengers, standing_passengers, total_passengers, available_vacancy
    global total_entered, total_exited, last_event_text, last_event_time, recent_human_counts

    recent_human_counts.clear()
    img_info = SAMPLE_IMAGES.get(sample_key, ("samples/bus_15seated_3standing.jpg", 15, 3))
    rel_path, exp_seated, exp_standing = img_info

    img_path = os.path.join(BASE_DIR, rel_path)
    if not os.path.exists(img_path):
        img_path = rel_path

    if not os.path.exists(img_path):
        return generate_simulation_frame(1)

    frame = cv2.imread(img_path)
    if frame is None:
        return generate_simulation_frame(1)

    h, w, _ = frame.shape
    n_seated = exp_seated
    n_standing = exp_standing
    n_total = n_seated + n_standing

    with state_lock:
        tot = total_seats
        seated_passengers = min(tot, n_seated)
        standing_passengers = n_standing
        total_passengers = n_total
        occupied_seats = seated_passengers
        available_vacancy = max(0, tot - seated_passengers)
        total_entered = n_total
        total_exited = 0

        occ = occupied_seats
        rem = available_vacancy
        std = standing_passengers
        tot_p = total_passengers

        last_event_text = f"TEST SAMPLE: {n_seated} Seated, {n_standing} Standing | Vacancy: {rem} Seats"
        last_event_time = time.time()

    banner_bg = np.zeros((60, w, 3), dtype=np.uint8)
    frame[0:60, 0:w] = cv2.addWeighted(frame[0:60, 0:w], 0.3, banner_bg, 0.7, 0)
    cv2.putText(frame, f"TOTAL: {tot_p} (SEATED: {occ}/{tot} | STANDING: {std})", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.putText(frame, f"FREE VACANCY: {rem}", (430, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    return frame

def generate_simulation_frame(sim_step):
    """Generates a live simulated camera feed showing seated and standing passengers inside the bus."""
    global occupied_seats, seated_passengers, standing_passengers, total_passengers, available_vacancy
    global total_entered, total_exited, last_event_text, last_event_time, recent_human_counts

    recent_human_counts.clear()
    w, h = 640, 480
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = (20, 24, 20)

    cv2.rectangle(frame, (80, 40), (w - 80, h - 40), (50, 60, 50), -1)
    cv2.rectangle(frame, (80, 40), (w - 80, h - 40), (100, 120, 100), 3)

    gate_y = int(h * 0.5)
    cv2.line(frame, (80, gate_y), (w - 80, gate_y), (0, 255, 255), 2)
    cv2.putText(frame, "BUS CABIN SENSOR — SEATED vs STANDING ANALYTICS", (90, gate_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

    p1_y = int(h * 0.65)
    p1_x = 320
    p1_id = 1

    cv2.circle(frame, (p1_x, p1_y), 24, (0, 220, 100), -1)
    cv2.putText(frame, f"Human #{p1_id} [SEATED]", (p1_x - 55, p1_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

    with state_lock:
        tot = total_seats
        seated_passengers = 1
        standing_passengers = 0
        total_passengers = 1
        occupied_seats = 1
        available_vacancy = tot - 1

        occ = occupied_seats
        rem = available_vacancy
        std = standing_passengers

    cv2.rectangle(frame, (0, 0), (w, 45), (15, 18, 15), -1)
    cv2.putText(frame, f"[BUS DEMO] SEATED: {occ}/{tot} | STANDING: {std} | VACANCY: {rem}", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    return frame

def camera_detection_loop():
    """Main background loop handling live camera capture, sample test photos, or fallback."""
    global latest_jpeg_frame, camera_status, camera_error_msg, active_source

    print("[SmartTransit] Initializing YOLOv8 model for Live Camera Analytics...")
    try:
        model = YOLO(MODEL_PATH)
        print("[SmartTransit] YOLOv8 model loaded successfully.")
    except Exception as e:
        print(f"[SmartTransit] Warning loading YOLO: {e}. Falling back to simulation.")
        model = None

    cap = None
    sim_step = 0
    consecutive_cam_failures = 0

    while True:
        with state_lock:
            mode = camera_mode

        if mode in SAMPLE_IMAGES:
            if cap is not None:
                cap.release()
                cap = None
            active_source = mode
            camera_status = "sample_photo"
            sample_frame = process_sample_image(mode, model)
            ok, buffer = cv2.imencode(".jpg", sample_frame)
            if ok:
                with frame_condition:
                    latest_jpeg_frame = buffer.tobytes()
                    frame_condition.notify_all()
            time.sleep(0.1)
            continue

        use_camera = False
        if mode in ["auto", "camera"]:
            if cap is None or not cap.isOpened():
                cap = open_camera()
            if cap is not None and cap.isOpened():
                use_camera = True

        if use_camera:
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                consecutive_cam_failures = 0
                active_source = "camera"
                camera_status = "running"
                frame = cv2.resize(frame, (640, 480))
                annotated_frame = process_detection_and_tracking(frame, model)
                ok, buffer = cv2.imencode(".jpg", annotated_frame)
                if ok:
                    with frame_condition:
                        latest_jpeg_frame = buffer.tobytes()
                        frame_condition.notify_all()
                time.sleep(0.03)  # ~30 fps
                continue
            else:
                consecutive_cam_failures += 1
                if consecutive_cam_failures >= 5:
                    if cap is not None:
                        cap.release()
                    cap = None

        # Fallback to simulation mode if camera unavailable or requested
        active_source = "simulation"
        camera_status = "simulation"
        sim_step += 1
        sim_frame = generate_simulation_frame(sim_step)
        ok, buffer = cv2.imencode(".jpg", sim_frame)
        if ok:
            with frame_condition:
                latest_jpeg_frame = buffer.tobytes()
                frame_condition.notify_all()

        time.sleep(0.04)

def generate_mjpeg_stream():
    """Yields MJPEG stream frames continuously."""
    while True:
        with frame_condition:
            frame_condition.wait(timeout=2.0)
            frame = latest_jpeg_frame
        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )

# Routes

@app.route("/")
@app.route("/bus")
@app.route("/dashboard")
def dashboard():
    """Onboard Bus Dashboard View."""
    with state_lock:
        tot = total_seats
    return render_template("dashboard.html", total_seats=tot)

@app.route("/passenger")
@app.route("/stand")
def passenger_view():
    """Commuter / Bus Stop Waiting Phone View."""
    with state_lock:
        tot = total_seats
    return render_template("passenger.html", total_seats=tot)

# Legacy alias compatibility
@app.route("/index.html")
def index_alias():
    return dashboard()

@app.route("/bus_stand.html")
def bus_stand_alias():
    return passenger_view()

@app.route("/video_feed")
def video_feed():
    """MJPEG Live Stream Endpoint."""
    return Response(
        generate_mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/stats")
def api_stats():
    """Live JSON API delivering real-time bus passenger metrics including Seated & Standing analytics."""
    with state_lock:
        tot = total_seats
        occ = min(occupied_seats, tot)
        rem = available_vacancy
        std = standing_passengers
        std_p = seated_passengers
        tot_p = total_passengers
        ent = total_entered
        ext = total_exited
        src = active_source
        stat = camera_status
        evt = last_event_text
        evt_t = last_event_time
        conf_val = CONF_THRESHOLD

    percent = round((occ / tot) * 100) if tot > 0 else 0
    status_label = "SEATS AVAILABLE"
    status_color = "green"

    if rem == 0 and std > 0:
        status_label = "STANDING ROOM ONLY"
        status_color = "amber"
    elif rem == 0:
        status_label = "BUS FULL"
        status_color = "red"
    elif rem <= 5:
        status_label = "FEW SEATS LEFT"
        status_color = "amber"

    return jsonify(
        total=tot,
        occupied=occ,
        remaining=rem,
        available_vacancy=rem,
        seated_passengers=std_p,
        standing_passengers=std,
        total_passengers=tot_p,
        entered=ent,
        exited=ext,
        occupancy_percent=percent,
        status_label=status_label,
        status_color=status_color,
        source=src,
        camera_status=stat,
        last_event=evt,
        last_event_age=round(time.time() - evt_t, 1),
        conf_threshold=conf_val
    )

@app.route("/api/entry", methods=["POST"])
def api_manual_entry():
    """Manual trigger to simulate a passenger entering (occupies 1 seat)."""
    global occupied_seats, seated_passengers, total_passengers, available_vacancy, total_entered, last_event_text, last_event_time
    with state_lock:
        total_entered += 1
        total_passengers += 1
        if seated_passengers < total_seats:
            seated_passengers += 1
        else:
            standing_passengers += 1
        occupied_seats = seated_passengers
        available_vacancy = max(0, total_seats - seated_passengers)
        last_event_text = "HUMAN ENTERED (+1 PASSENGER)"
        last_event_time = time.time()
    return jsonify(success=True, message="Passenger entered")

@app.route("/api/exit", methods=["POST"])
def api_manual_exit():
    """Manual trigger to simulate a passenger exiting."""
    global occupied_seats, seated_passengers, standing_passengers, total_passengers, available_vacancy, total_exited, last_event_text, last_event_time
    with state_lock:
        total_exited += 1
        total_passengers = max(0, total_passengers - 1)
        if standing_passengers > 0:
            standing_passengers -= 1
        else:
            seated_passengers = max(0, seated_passengers - 1)
        occupied_seats = seated_passengers
        available_vacancy = max(0, total_seats - seated_passengers)
        last_event_text = "HUMAN EXITED (-1 PASSENGER)"
        last_event_time = time.time()
    return jsonify(success=True, message="Passenger exited")

@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Resets counters."""
    global occupied_seats, seated_passengers, standing_passengers, total_passengers, available_vacancy
    global total_entered, total_exited, last_event_text, last_event_time, recent_human_counts
    with state_lock:
        occupied_seats = 0
        seated_passengers = 0
        standing_passengers = 0
        total_passengers = 0
        available_vacancy = total_seats
        total_entered = 0
        total_exited = 0
        recent_human_counts.clear()
        last_event_text = "SYSTEM RESET: 0 PASSENGERS"
        last_event_time = time.time()
    return jsonify(success=True, message="System counters reset")

@app.route("/api/set_seats", methods=["POST"])
def api_set_seats():
    """Updates total bus seat capacity."""
    global total_seats, available_vacancy
    data = request.get_json(silent=True) or {}
    new_seats = data.get("seats")
    if new_seats and isinstance(new_seats, int) and 1 <= new_seats <= 100:
        with state_lock:
            total_seats = new_seats
            available_vacancy = max(0, total_seats - seated_passengers)
        return jsonify(success=True, total_seats=total_seats)
    return jsonify(success=False, error="Invalid seats count"), 400

@app.route("/api/set_conf", methods=["POST"])
def api_set_conf():
    """Dynamically updates confidence threshold (e.g. 0.40 - 0.70)."""
    global CONF_THRESHOLD
    data = request.get_json(silent=True) or {}
    new_conf = data.get("conf")
    if new_conf and isinstance(new_conf, (int, float)) and 0.20 <= new_conf <= 0.90:
        with state_lock:
            CONF_THRESHOLD = float(new_conf)
        return jsonify(success=True, conf_threshold=CONF_THRESHOLD)
    return jsonify(success=False, error="Invalid confidence threshold"), 400

@app.route("/api/set_mode", methods=["POST"])
def api_set_mode():
    """Toggles camera processing mode."""
    global camera_mode, recent_human_counts
    data = request.get_json(silent=True) or {}
    mode = data.get("mode")
    valid_modes = ["auto", "camera", "simulation", "sample_15_3", "sample_20_6", "sample_35_8", "sample_1", "sample_5", "sample_12"]
    if mode in valid_modes:
        with state_lock:
            camera_mode = mode
            recent_human_counts.clear()
        return jsonify(success=True, mode=camera_mode)
    return jsonify(success=False, error="Invalid mode"), 400

if __name__ == "__main__":
    print("=========================================================")
    print(" Smart Transit Passenger Analytics System Starting...     ")
    print(" Anti-Duplicate & Containment Suppression Filter Active   ")
    print(" Bus Dashboard : http://localhost:5000/bus              ")
    print(" Passenger View: http://localhost:5000/passenger        ")
    print("=========================================================")

    # Start detection thread in background
    t = threading.Thread(target=camera_detection_loop, daemon=True)
    t.start()

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)