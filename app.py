"""Smart Traffic System dashboard (Flask). Run:  python app.py
Open http://127.0.0.1:5000
"""
import threading, time, cv2
from flask import Flask, Response, jsonify, render_template

# ---------------- CONFIG (edit these) ----------------
VIDEOS = ["data/videos/lane1.mp4", "data/videos/lane2.mp4", "data/videos/lane3.mp4", "data/videos/lane4.mp4"]
MODEL_PATH = "models/best.pt"
IMGSZ, CONF = 512, 0.35   # 640 is slightly more accurate but slower on CPU
MAX_DISPLAY_FPS = 15      # frames sent to the browser per second
BOX_MIN_AGE = 1.5         # boxes stay visible at least this long; the limit grows automatically
                          # to 1.3 x the measured detector round time on slow CPUs
DISPLAY_W = 480
AMBULANCE_NAME = "ambulance"
SIM_SECONDS = 10          # how long a simulated ambulance stays "visible"
# -----------------------------------------------------

from ultralytics import YOLO
from traffic_logic import TrafficLogic

# ============ ADAPTER to traffic_logic.TrafficLogic (real API) ============
class Controller:
    def __init__(self, n):
        self.logic = TrafficLogic(n)
        self.n = n
        self.last = {}
    def step(self, counts, ambulances, now):
        """Call ~1x/sec: feed every lane, then advance the signal state machine."""
        for i in range(self.n):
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
                lane.boxes, lane.counts, lane.amb_seen = [], {}, False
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
            boxes, counts = [], {}
            for b in r.boxes:
                name = names[int(b.cls)]
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2, name, float(b.conf)))
                counts[name] = counts.get(name, 0) + 1
            with lane.lock:
                lane.boxes, lane.counts, lane.box_time = boxes, counts, time.time()
                lane.amb_seen = counts.get(AMBULANCE_NAME, 0) > 0
            detect_fps["v"] = 1 / max(1e-3, time.time() - t0)
        cycle["v"] = time.time() - round_t0

def control_loop():
    while True:
        now = time.time()
        counts, amb = [], []
        for lane in lanes:
            with lane.lock:
                counts.append(dict(lane.counts))
                amb.append(lane.amb_seen or now < lane.sim_until)
        with ctrl_lock:
            ctrl.step(counts, amb, now)
        time.sleep(1.0)

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html", n=len(lanes))

@app.route("/static_style.css")
def style_css():
    with open("templates/style.css", encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/css")

@app.route("/analysis")
def analysis():
    return render_template("analysis.html")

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
    return jsonify(ok=True)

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