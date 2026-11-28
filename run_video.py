"""run_video.py - annotate one video and report FPS (Day 1).

Usage:
    python run_video.py data/videos/lane1.mp4
    python run_video.py data/videos/lane1.mp4 --skip 3 --show
"""
import argparse
import time
import cv2
from detector import TrafficDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="path to input video")
    ap.add_argument("--out", default="output/annotated.mp4")
    ap.add_argument("--skip", type=int, default=2,
                    help="run YOLO on every Nth frame (reuse boxes in between)")
    ap.add_argument("--width", type=int, default=640, help="resize width")
    ap.add_argument("--show", action="store_true", help="show live window (q to quit)")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO input size (try 480 or 416)")
    args = ap.parse_args()
    

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = args.width / w0
    size = (args.width, int(h0 * scale))

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, size)
    detector = TrafficDetector(imgsz=args.imgsz)

    frame_no, processed, dets = 0, 0, []
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, size)
        if frame_no % args.skip == 0:
            dets = detector.detect(frame)
            processed += 1
        counts = detector.count(dets)
        detector.draw(frame, dets)
        cv2.putText(frame, f"Vehicles: {sum(counts.values())}  {counts}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        writer.write(frame)
        if args.show:
            cv2.imshow("ITMS - Day 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_no += 1

    elapsed = time.time() - start
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Frames read: {frame_no} | YOLO runs: {processed}")
    print(f"Total time: {elapsed:.1f}s | Overall FPS: {frame_no / elapsed:.1f} "
          f"| Detector FPS: {processed / elapsed:.1f}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()