"""Smart Traffic System dashboard (Flask). Run:  python app.py
Open http://127.0.0.1:5000
"""
import os, csv, threading, time, cv2
from collections import deque
import torch
cv2.setNumThreads(1)                                   # stop OpenCV fighting the model for CPU
torch.set_num_threads(max(2, (os.cpu_count() or 4) - 2))
from flask import Flask, Response, jsonify, render_template, request
from prepare_videos import convert

# ---------------- CONFIG (edit these) ----------------
VIDEOS = ["videos_small/lane1.mp4", "videos_small/lane2.mp4", "videos_small/lane3.mp4", "videos_small/lane4.mp4"]  # made by prepare_videos.py
MODEL_PATH = "models/best.pt"
IMGSZ, CONF = 640, 0.30   # 512 is a little faster; 640 separated ambulances from cars better in tests
AMB_CONF = 0.70           # ambulance boxes below this confidence are ignored (fewer false overrides)
AMB_RIVAL_IOU = 0.5       # an ambulance box is dropped if another vehicle class overlaps it this much ...
AMB_HIST_N = 8            # persistence check: look at the last N detections of a lane ...
AMB_HIST_MIN = 4          # ... the ambulance must appear in at least this many, in the same area
AMB_STICKY = 1.5          # keep the ambulance flag on this long after the last confirmed detection
AMB_NEAR = 2.0            # "same area" = box centres within this many box-sizes of the latest box
AMB_RIVAL_MARGIN = 0.15   # ... and is within this confidence margin of it (model is torn between classes)
MAX_DISPLAY_FPS = 15      # frames sent to the browser per second
BOX_MIN_AGE = 1.5         # boxes stay visible at least this long; the limit grows automatically
                          # to 1.3 x the measured detector round time on slow CPUs
DISPLAY_W = 480
UPLOAD_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_MB = 300
MAX_UPLOAD_SECONDS = 180   # only the first 3 minutes of an uploaded video are used
AMB_DIR = "ambulance_log"  # crops + CSV of every ambulance detection (for checking false positives)
# Results shown on the "How it works" page. Edit after your evaluation (these are VALIDATION numbers
# copied from the training log; replace "test" with your test-split numbers when you have them).
RESULTS = {
    "validation": {"note": "Validation split, best epoch (41 of 50). Training ran all 50 epochs.",
                   "precision": 0.905, "recall": 0.829, "mAP50": 0.884, "mAP50_95": 0.631},
    "test": {"note": "Test split: 506 images, 854 boxes, 640 px, CPU. Precision and recall are at the confidence with the best F1 (Ultralytics default).",
             "precision": 0.852, "recall": 0.821, "mAP50": 0.846, "mAP50_95": 0.607,
             "per_class": [   # class, images, boxes, P, R, mAP50, mAP50-95
                 ["two_wheeler", 105, 159, 0.902, 0.812, 0.876, 0.535],
                 ["auto", 96, 167, 0.812, 0.826, 0.872, 0.664],
                 ["car", 93, 187, 0.873, 0.811, 0.861, 0.578],
                 ["lcv", 16, 16, 0.789, 0.750, 0.621, 0.505],
                 ["bus", 91, 140, 0.932, 0.785, 0.867, 0.632],
                 ["truck", 111, 139, 0.855, 0.850, 0.870, 0.496],
                 ["ambulance", 43, 46, 0.803, 0.913, 0.953, 0.836]]},
}
AMBULANCE_NAME = "ambulance"
SIM_SECONDS = 10          # how long a simulated ambulance stays "visible"
# -----------------------------------------------------

from ultralytics import YOLO
import traffic_logic as TL
from traffic_logic import TrafficLogic

# ============ ADAPTER to traffic_logic.TrafficLogic (real API) ============
class Controller:
    def __init__(self, n):
        self.logic = TrafficLogic(n)
        self.n = n
        self.last = {}
    def feed(self, counts, ambulances, fresh, now):
        """Only lanes with a NEW detection are fed, so the logic's 'ambulance in 3 of the last 5
        updates' rule counts separate detections. Called ~4x per second."""
        for i in range(self.n):
            if fresh[i]:
                self.logic.update_lane(i, counts[i], ambulance=ambulances[i], now=now)
        self.last = self.logic.status(now)    # keeps density scores in step with the live counts
    def tick(self, now):
        """Advance the signal state machine. Called once per second."""
        self.last = self.logic.tick(now)
    def state(self):
        return self.last
    def log(self):
        return list(self.logic.cycle_log)
# ===========================================================================

class Lane:
    def __init__(self, i, path):
        self.i, self.path = i, path
        self.frame = None          # latest raw frame (for detector)
        self.jpeg = None           # latest annotated jpeg (for browser)
        self.boxes = []            # [(x1,y1,x2,y2,name,conf)]
        self.box_time = 0.0        # when boxes were last updated
        self.det_id = 0            # increments on every new detection
        self.last_amb_save = 0.0
        self.last_cand_save = 0.0
        self.amb_until = 0.0       # ambulance flag stays on until this time (smooths gaps between detections)
        self.amb_hist = []         # best ambulance box (or None) of the last detections
        self.dbg = {"detections": 0, "ambulance_boxes_seen": 0, "dropped_low_conf": 0,
                    "dropped_rival_class": 0, "candidates": 0, "confirmed_detections": 0, "recent_conf": []}
        self.pending_path = None   # set by upload/reset: reader switches to this file
        self.upload_status = ""
        self.counts = {}
        self.amb_seen = False
        self.sim_until = 0.0
        self.lock = threading.Lock()

lanes = [Lane(i, p) for i, p in enumerate(VIDEOS)]
model = YOLO(MODEL_PATH)
names = model.names
ctrl = Controller(len(lanes))
ctrl_lock = threading.Lock()
detect_fps = {"v": 0.0}
amb_enabled = {"v": True}   # demo switch: when off, the signal ignores ambulances
history = deque(maxlen=300)   # one point per second: scores and totals per lane
events = deque(maxlen=200)    # human-readable signal and ambulance events
amb_records = deque(maxlen=100)
os.makedirs(AMB_DIR, exist_ok=True)
def add_event(text, kind="info"):
    events.append({"t": time.time(), "text": text, "kind": kind})
cycle = {"v": 2.0}        # seconds for the detector to visit all lanes once

def open_cap(path):
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        return None, 25, 1
    f = c.get(cv2.CAP_PROP_FPS) or 25
    return c, f, max(1, round(f / MAX_DISPLAY_FPS))   # step: skip frames, keep real-time speed

def reader(lane):
    """Plays the lane video in a loop at its native speed and draws the latest boxes.
    Switches to a new file when an upload or reset sets lane.pending_path."""
    cap, src_fps, step = open_cap(lane.path)
    if cap is None:
        print(f"[lane {lane.i+1}] cannot open {lane.path}")
    while True:
        with lane.lock:
            newp, lane.pending_path = lane.pending_path, None
        if newp:
            if cap:
                cap.release()
            lane.path = newp
            cap, src_fps, step = open_cap(newp)
            with lane.lock:
                lane.boxes, lane.counts, lane.amb_seen = [], {}, False
            continue
        if cap is None:
            time.sleep(0.2); continue
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:   # end of a short clip: reopen from the start (more reliable than seeking)
            cap.release()
            cap, src_fps, step = open_cap(lane.path)
            with lane.lock:
                lane.boxes, lane.amb_seen = [], False
            time.sleep(0.05); continue
        for _ in range(step - 1):
            cap.grab()
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (DISPLAY_W, int(h * DISPLAY_W / w)))
        with lane.lock:
            lane.frame = frame
            boxes = list(lane.boxes) if time.time() - lane.box_time <= max(BOX_MIN_AGE, 1.3 * cycle["v"]) else []
        out = frame.copy()
        for x1, y1, x2, y2, name, conf in boxes:
            col = (0, 0, 255) if name == AMBULANCE_NAME else (0, 200, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            cv2.putText(out, f"{name} {conf:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        ok2, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok2:
            lane.jpeg = buf.tobytes()
        time.sleep(max(0, step / src_fps - (time.time() - t0)))

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0

def amb_persistent(hist):
    """True if an ambulance box was seen in >= AMB_HIST_MIN of the last AMB_HIST_N detections,
    all in roughly the same area, and the latest sighting is one of the last 2 detections."""
    idx = [k for k, h in enumerate(hist) if h]
    if len(idx) < AMB_HIST_MIN or idx[-1] < len(hist) - 2:
        return False
    ref = hist[idx[-1]]
    cx, cy = (ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2
    size = max(ref[2] - ref[0], ref[3] - ref[1], 1)
    near = sum(1 for k in idx
               if abs((hist[k][0] + hist[k][2]) / 2 - cx) <= AMB_NEAR * size
               and abs((hist[k][1] + hist[k][3]) / 2 - cy) <= AMB_NEAR * size)
    return near >= AMB_HIST_MIN

def detector_worker():
    """ONE shared model; cycles through the lanes."""
    while True:
        round_t0 = time.time()
        for lane in lanes:
            with lane.lock:
                frame = None if lane.frame is None else lane.frame.copy()
            if frame is None:
                time.sleep(0.05); continue
            t0 = time.time()
            r = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
            raw = []
            for b in r.boxes:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                raw.append((x1, y1, x2, y2, names[int(b.cls)], float(b.conf)))
            boxes, counts, amb_hits = [], {}, []
            for x1, y1, x2, y2, name, cf in raw:
                if name == AMBULANCE_NAME:
                    lane.dbg["ambulance_boxes_seen"] += 1
                    lane.dbg["recent_conf"] = (lane.dbg["recent_conf"] + [round(cf, 2)])[-15:]
                    if cf < AMB_CONF:
                        lane.dbg["dropped_low_conf"] += 1
                        continue
                    rival = any(o[4] != AMBULANCE_NAME and iou((x1, y1, x2, y2), o[:4]) > AMB_RIVAL_IOU
                                and o[5] >= cf - AMB_RIVAL_MARGIN for o in raw)
                    if rival:
                        lane.dbg["dropped_rival_class"] += 1
                        continue
                    lane.dbg["candidates"] += 1
                    amb_hits.append((x1, y1, x2, y2, cf))
                boxes.append((x1, y1, x2, y2, name, cf))
                counts[name] = counts.get(name, 0) + 1
            best = max(amb_hits, key=lambda h: h[4]) if amb_hits else None
            lane.amb_hist = (lane.amb_hist + [best])[-AMB_HIST_N:]
            confirmed = amb_persistent(lane.amb_hist)
            lane.dbg["detections"] += 1
            lane.dbg["confirmed_detections"] += int(confirmed)
            if amb_hits and not confirmed:    # not yet persistent: do not show or count it
                boxes = [b for b in boxes if b[4] != AMBULANCE_NAME]
                counts.pop(AMBULANCE_NAME, None)
            with lane.lock:
                lane.boxes, lane.counts, lane.box_time = boxes, counts, time.time()
                lane.amb_seen = confirmed
                if confirmed:
                    lane.amb_until = time.time() + AMB_STICKY
                lane.det_id += 1
            if amb_hits:
                tnow = time.time()
                timer = "last_amb_save" if confirmed else "last_cand_save"
                if tnow - getattr(lane, timer) > 5:
                    setattr(lane, timer, tnow)
                    x1, y1, x2, y2, cf = best
                    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                    if crop.size:
                        fn = f"lane{lane.i+1}_{int(tnow)}{'' if confirmed else '_cand'}.jpg"
                        cv2.imwrite(os.path.join(AMB_DIR, fn), crop)
                        rec = {"t": tnow, "lane": lane.i + 1, "conf": round(cf, 2), "file": fn}
                        if confirmed:
                            amb_records.append(rec)      # dashboard list shows confirmed detections only
                        with open(os.path.join(AMB_DIR, "ambulance_log.csv"), "a", newline="") as f:
                            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rec["lane"], rec["conf"], fn, int(confirmed)])
            detect_fps["v"] = 1 / max(1e-3, time.time() - t0)
        cycle["v"] = time.time() - round_t0

def control_loop():
    last_id = [0] * len(lanes)
    prev = {"key": None, "amb": None}
    last_tick = 0.0
    while True:
        now = time.time()
        counts, amb, fresh = [], [], []
        for i, lane in enumerate(lanes):
            with lane.lock:
                counts.append(dict(lane.counts))
                sim = now < lane.sim_until
                amb.append((lane.amb_seen or now < lane.amb_until or sim) and amb_enabled["v"])
                fresh.append(lane.det_id != last_id[i] or sim)   # a simulated ambulance counts every pass
                last_id[i] = lane.det_id
        do_tick = False
        with ctrl_lock:
            ctrl.feed(counts, amb, fresh, now)
            if now - last_tick >= 1.0:
                last_tick, do_tick = now, True
                ctrl.tick(now)
            st = ctrl.state()
        if do_tick and st:
            history.append({"t": now, "scores": st.get("scores", []), "totals": [sum(c.values()) for c in counts]})
            key = (st.get("current_lane"), st.get("phase"))
            if key != prev["key"] and st.get("phase"):
                n = st["current_lane"] + 1
                if st["phase"] == "GREEN":
                    sc = st["scores"][st["current_lane"]]
                    add_event(f"Lane {n} GREEN for {st['remaining']} s (density score {sc:.1f})",
                              "amb" if st.get("override") else "green")
                else:
                    add_event(f"Lane {n} ORANGE", "orange")
                prev["key"] = key
            if st.get("ambulance_lane") != prev["amb"]:
                if st.get("ambulance_lane") is not None:
                    add_event(f"Ambulance confirmed in Lane {st['ambulance_lane'] + 1}: override requested", "amb")
                prev["amb"] = st.get("ambulance_lane")
        time.sleep(0.25)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

@app.route("/")
def index():
    return render_template("index.html", n=len(lanes))

@app.route("/analysis")
def analysis():
    from flask import redirect
    return redirect("/#analytics")

def mjpeg(lane):
    while True:
        if lane.jpeg:
            yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + lane.jpeg + b"\r\n"
        time.sleep(0.05)

@app.route("/video/<int:i>")
def video(i):
    return Response(mjpeg(lanes[i]), mimetype="multipart/x-mixed-replace; boundary=f")

@app.route("/status_api")
def status_api():
    now = time.time()
    with ctrl_lock:
        st = ctrl.state()
    out = []
    for lane in lanes:
        with lane.lock:
            out.append({"lane": lane.i + 1, "counts": dict(lane.counts),
                        "total": sum(lane.counts.values()),
                        "ambulance": lane.amb_seen or now < lane.amb_until or now < lane.sim_until,
                        "simulated": now < lane.sim_until, "upload": lane.upload_status})
    return jsonify({"state": st, "lanes": out, "detect_fps": round(detect_fps["v"], 1), "amb_enabled": amb_enabled["v"]})

@app.route("/simulate_ambulance/<int:i>", methods=["POST"])
def simulate(i):
    lanes[i].sim_until = time.time() + SIM_SECONDS
    add_event(f"DEMO: ambulance simulated on Lane {i+1}", "amb")
    return jsonify(ok=True)

def handle_upload(i, src):
    lane = lanes[i]
    try:
        lane.upload_status = "Converting video, please wait..."
        dst = f"videos_small/upload_lane{i+1}_{int(time.time())}.mp4"
        if convert(src, dst, max_seconds=MAX_UPLOAD_SECONDS):
            lane.pending_path = dst
            lane.upload_status = "Playing your uploaded video"
            add_event(f"Video uploaded for Lane {i+1}", "info")
        else:
            lane.upload_status = "Could not read this video. Old clip kept."
    except Exception as e:
        lane.upload_status = f"Upload failed: {e}"

@app.route("/upload/<int:i>", methods=["POST"])
def upload(i):
    if not 0 <= i < len(lanes):
        return jsonify(ok=False, error="No such lane"), 404
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify(ok=False, error="No file chosen"), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in UPLOAD_EXTS:
        return jsonify(ok=False, error="Use .mp4, .avi, .mov or .mkv"), 400
    os.makedirs("uploads", exist_ok=True)
    path = os.path.join("uploads", f"lane{i+1}_{int(time.time())}{ext}")   # our own filename, never the user's
    f.save(path)
    lanes[i].upload_status = "Uploaded, converting..."
    threading.Thread(target=handle_upload, args=(i, path), daemon=True).start()
    return jsonify(ok=True)

@app.errorhandler(413)
def too_big(e):
    return jsonify(ok=False, error=f"File too large (max {MAX_UPLOAD_MB} MB)"), 413

@app.route("/toggle_ambulance", methods=["POST"])
def toggle_ambulance():
    amb_enabled["v"] = not amb_enabled["v"]
    add_event("Ambulance priority " + ("ON" if amb_enabled["v"] else "OFF (detections still shown, signal ignores them)"), "info")
    return jsonify(ok=True, enabled=amb_enabled["v"])

@app.route("/reset_videos", methods=["POST"])
def reset_videos():
    for l in lanes:
        l.pending_path = VIDEOS[l.i]
        l.upload_status = ""
    add_event("Demo clips restored on all lanes", "info")
    return jsonify(ok=True)

@app.route("/debug_amb")
def debug_amb():
    return jsonify({"settings": {"IMGSZ": IMGSZ, "CONF": CONF, "AMB_CONF": AMB_CONF, "AMB_HIST_N": AMB_HIST_N,
                                 "AMB_HIST_MIN": AMB_HIST_MIN}, "detector_fps": round(detect_fps["v"], 1),
                    "round_seconds": round(cycle["v"], 2),
                    "lanes": {f"lane{l.i+1}": l.dbg for l in lanes}})

@app.route("/history.json")
def history_json():
    return jsonify(list(history))

@app.route("/events.json")
def events_json():
    return jsonify(list(events)[::-1])

@app.route("/ambulance_log.json")
def ambulance_json():
    return jsonify(list(amb_records)[::-1])

@app.route("/ambulance_crop/<name>")
def ambulance_crop(name):
    from flask import send_from_directory
    return send_from_directory(AMB_DIR, os.path.basename(name))

@app.route("/config.json")
def config_json():
    return jsonify({"min_green": TL.MIN_GREEN, "max_green": TL.MAX_GREEN, "k": TL.K,
                    "orange": TL.ORANGE_TIME, "max_wait": TL.MAX_WAIT, "pcu": TL.PCU,
                    "amb_window": TL.AMBULANCE_WINDOW, "amb_confirm": TL.AMBULANCE_CONFIRM,
                    "amb_hold": TL.AMBULANCE_HOLD, "hist_n": AMB_HIST_N, "hist_min": AMB_HIST_MIN, "classes": [names[k] for k in sorted(names)],
                    "imgsz": IMGSZ, "conf": CONF, "amb_conf": AMB_CONF, "results": RESULTS})

@app.route("/cycle_log.json")
def cycle_log():
    with ctrl_lock:
        return jsonify(ctrl.log())

if __name__ == "__main__":
    for l in lanes:
        threading.Thread(target=reader, args=(l,), daemon=True).start()
    threading.Thread(target=detector_worker, daemon=True).start()
    threading.Thread(target=control_loop, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)