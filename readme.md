# Traffic AI (capstone)

Day 1: run YOLOv8 on one video.

    python -m venv .venv
    .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate (Mac/Linux)
    pip install -r requirements.txt
    python run_video.py data/videos/lane1.mp4 --show