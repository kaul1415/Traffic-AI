"""Smart Traffic System dashboard (Flask). Run:  python app.py
Open http://127.0.0.1:5000
"""
import os, csv, threading, time, cv2
from collections import deque
import torch
cv2.setNumThreads(1)                                   # stop OpenCV fighting the model for CPU
torch.set_num_threads(max(2, (os.cpu_count() or 4) - 2))
from flask import Flask, Response, jsonify, render_template

# ---------------- CONFIG (edit these) ----------------
VIDEOS = ["videos_small/lane1.mp4", "videos_small/lane2.mp4", "videos_small/lane3.mp4", "videos_small/lane4.mp4"]  # made by prepare_videos.py
MODEL_PATH = "models/best.pt"
IMGSZ, CONF = 512, 0.30   # 640 is slightly more accurate but slower on CPU
AMB_CONF = 0.55           # ambulance boxes below this confidence are ignored (fewer false overrides)
MAX_DISPLAY_FPS = 15      # frames sent to the browser per second
BOX_MIN_AGE = 1.5         # boxes stay visible at least this long; the limit grows automatically
                          # to 1.3 x the measured detector round time on slow CPUs
DISPLAY_W = 480
AMB_DIR = "ambulance_log"  # crops + CSV of every ambulance detection (for checking false positives)
# Results shown on the "How it works" page. Edit after your evaluation (these are VALIDATION numbers
# copied from the training log; replace "test" with your test-split numbers when you have them).
RESULTS = {
    "validation": {"note": "Validation split, last logged epoch (41). Training stopped early (compute limit).",
                   "precision": 0.905, "recall": 0.829, "mAP50": 0.884, "mAP50_95": 0.631},
    "test": None,   # e.g. {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}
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
    def step(self, counts, ambulances, fresh, now):
        """Call ~1x/sec. Only lanes with a NEW detection are fed to the logic, so the
        'ambulance seen in 3 of last 5 updates' rule counts real, separate detections."""
        for i in range(self.n):
            if fresh[i]:
                self.logic.update_lane(i, counts[i], ambulance=ambulances[i], now=now)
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
history = deque(maxlen=300)   # one point per second: scores and totals per lane
events = deque(maxlen=200)    # human-readable signal and ambulance events
amb_records = deque(maxlen=100)
os.makedirs(AMB_DIR, exist_ok=True)
def add_event(text, kind="info"):
    events.append({"t": time.time(), "text": text, "kind": kind})
cycle = {"v": 2.0}        # seconds for the detector to visit all lanes once

def reader(lane):
    """Plays the lane video in a loop at its native speed and draws the latest boxes."""
    cap = cv2.VideoCapture(lane.path)
    if not cap.isOpened():
        print(f"[lane {lane.i+1}] cannot open {lane.path}"); return
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(src_fps / MAX_DISPLAY_FPS))   # skip frames, keep real-time speed
    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:   # end of a short clip: reopen from the start (more reliable than seeking)
            cap.release()
            cap = cv2.VideoCapture(lane.path)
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
            boxes, counts, amb_hits = [], {}, []
            for b in r.boxes:
                name = names[int(b.cls)]
                if name == AMBULANCE_NAME and float(b.conf) < AMB_CONF:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2, name, float(b.conf)))
                if name == AMBULANCE_NAME:
                    amb_hits.append((x1, y1, x2, y2, float(b.conf)))
                counts[name] = counts.get(name, 0) + 1
            with lane.lock:
                lane.boxes, lane.counts, lane.box_time = boxes, counts, time.time()
                lane.amb_seen = counts.get(AMBULANCE_NAME, 0) > 0
                lane.det_id += 1
            if amb_hits and time.time() - lane.last_amb_save > 5:
                lane.last_amb_save = time.time()
                x1, y1, x2, y2, cf = max(amb_hits, key=lambda h: h[4])
                crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size:
                    fn = f"lane{lane.i+1}_{int(time.time())}.jpg"
                    cv2.imwrite(os.path.join(AMB_DIR, fn), crop)
                    rec = {"t": time.time(), "lane": lane.i + 1, "conf": round(cf, 2), "file": fn}
                    amb_records.append(rec)
                    with open(os.path.join(AMB_DIR, "ambulance_log.csv"), "a", newline="") as f:
                        csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), rec["lane"], rec["conf"], fn])
            detect_fps["v"] = 1 / max(1e-3, time.time() - t0)
        cycle["v"] = time.time() - round_t0

def control_loop():
    last_id = [0] * len(lanes)
    prev = {"key": None, "amb": None}
    while True:
        now = time.time()
        counts, amb, fresh = [], [], []
        for i, lane in enumerate(lanes):
            with lane.lock:
                counts.append(dict(lane.counts))
                sim = now < lane.sim_until
                amb.append(lane.amb_seen or sim)
                fresh.append(lane.det_id != last_id[i] or sim)   # simulated ambulance counts every second
                last_id[i] = lane.det_id
        with ctrl_lock:
            ctrl.step(counts, amb, fresh, now)
            st = ctrl.state()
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
        time.sleep(1.0)

app = Flask(__name__)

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
                        "ambulance": lane.amb_seen or now < lane.sim_until,
                        "simulated": now < lane.sim_until})
    return jsonify({"state": st, "lanes": out, "detect_fps": round(detect_fps["v"], 1)})

@app.route("/simulate_ambulance/<int:i>", methods=["POST"])
def simulate(i):
    lanes[i].sim_until = time.time() + SIM_SECONDS
    add_event(f"DEMO: ambulance simulated on Lane {i+1}", "amb")
    return jsonify(ok=True)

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
                    "amb_hold": TL.AMBULANCE_HOLD, "classes": [names[k] for k in sorted(names)],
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