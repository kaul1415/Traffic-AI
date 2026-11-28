"""Make light copies of your demo clips: 640x360 (16:9, letterboxed), 15 FPS.
Originals are NOT touched. Run once, from the project folder:

    python prepare_videos.py "data/clipA.mp4" "data/clipB.mp4" "data/clipC.mp4" "data/clipD.mp4"

The 1st file becomes Lane 1, the 2nd Lane 2, and so on.
Outputs: videos_small/lane1.mp4 ... laneN.mp4  (app.py reads these by default)
"""
import os, sys, cv2

W, H, FPS = 640, 360, 15

def convert(src, dst, max_seconds=None):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"  cannot open {src}"); return False
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    i = written = 0
    while True:
        ok, f = cap.read()
        if not ok or (max_seconds and i / src_fps > max_seconds):
            break
        # keep real-time speed: write a frame only when the output clock is due
        if i * FPS / src_fps >= written:
            h, w = f.shape[:2]
            s = min(W / w, H / h)
            nw, nh = max(1, int(w * s)), max(1, int(h * s))
            f = cv2.resize(f, (nw, nh))
            canvas = cv2.copyMakeBorder(f, (H - nh) // 2, H - nh - (H - nh) // 2,
                                        (W - nw) // 2, W - nw - (W - nw) // 2,
                                        cv2.BORDER_CONSTANT, value=(0, 0, 0))
            out.write(canvas); written += 1
        i += 1
    cap.release(); out.release()
    print(f"  {src}: {i} frames in -> {written} frames out ({written / FPS:.1f} s)")
    return written > 0

if __name__ == "__main__":
    files = sys.argv[1:]
    if not files:
        print(__doc__); sys.exit(1)
    os.makedirs("videos_small", exist_ok=True)
    for n, src in enumerate(files, 1):
        dst = f"videos_small/lane{n}.mp4"
        print(f"Lane {n}:")
        convert(src, dst)
    print("Done. Now run: python app.py")