# Smart Traffic System

Adaptive traffic-signal control with YOLOv8 vehicle detection and ambulance priority, for Indian road traffic.
Capstone project, B.Tech CSE, J.C. Bose University of Science & Technology, YMCA, Faridabad.

Author: Anmol Kaul 

![Dashboard](docs/screenshots/live.png)

## What it does

A fixed-timer signal gives every lane the same green time, even when one lane is empty and another is jammed, and an ambulance waits in the queue like everyone else. This project replaces the fixed timer with a controller driven by what the cameras actually see:

1. Four lane videos are analysed by **one shared YOLOv8n model** trained on Indian vehicle classes.
2. Each lane gets a **density score** (vehicle count weighted by vehicle size).
3. The busiest lane gets the green, for a time that grows with its score (bounded between a minimum and a maximum).
4. If an **ambulance** is confirmed in a lane, the current green is cut short through a safe orange, the ambulance lane gets green, and normal cycling resumes afterwards.
5. A web dashboard shows the live video, signals, density, charts, an event log and the saved ambulance detections.

## Detected classes

`two_wheeler`, `auto`, `car`, `lcv`, `bus`, `truck`, `ambulance` (7 classes).
COCO-pretrained YOLO has no auto-rickshaw or ambulance class, so the model was fine-tuned on Indian road data.

## Results

Measured on the held-out **test split** (506 images, 854 boxes), 640 px, CPU.
Precision and recall are at the confidence with the best F1 (the Ultralytics default).

| Class | Images | Boxes | P | R | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| **all** | 506 | 854 | 0.852 | 0.821 | 0.846 | 0.607 |
| two_wheeler | 105 | 159 | 0.902 | 0.812 | 0.876 | 0.535 |
| auto | 96 | 167 | 0.812 | 0.826 | 0.872 | 0.664 |
| car | 93 | 187 | 0.873 | 0.811 | 0.861 | 0.578 |
| lcv | 16 | 16 | 0.789 | 0.750 | 0.621 | 0.505 |
| bus | 91 | 140 | 0.932 | 0.785 | 0.867 | 0.632 |
| truck | 111 | 139 | 0.855 | 0.850 | 0.870 | 0.496 |
| ambulance | 43 | 46 | 0.803 | 0.913 | 0.953 | 0.836 |

Inference speed: about 78 ms per image on an Intel Core i5-12450H (CPU only), roughly 8 to 10 FPS shared across four lanes in the live app.

**Reading these numbers honestly**

- LCV has only 16 test boxes and ambulance only 46, so those rows are weak evidence.
- Training ran the full 50 epochs. `best.pt` is the epoch with the best fitness (epoch 41): validation P 0.905, R 0.829, mAP50 0.884, mAP50-95 0.631 (epoch 50: 0.889, 0.854, 0.881, 0.630). Validation scores were flat from about epoch 30, and the validation box and distribution-focal losses stopped improving while the training losses kept falling, a mild sign of overfitting.
- In the normalized test confusion matrix, about 12% of LCV boxes and 3% of car boxes were predicted as ambulance (roughly 2 of 16 LCVs and 5 of 187 cars, read from rounded values). White box-shaped vehicles are the main source of false ambulances. Figures are in `docs/figures/`.
- The test split comes from the same datasets as training, and a duplicate-image check was not completed, so it may be easier than real footage.

### Ambulance false alarms (live test)

On the demo footage the model alone mislabelled some cars, buses and trucks as ambulances. A confidence threshold could not separate them from the real ambulance, so the app uses three filters:

1. Ambulance boxes below `AMB_CONF` (0.70) are ignored.
2. A rival-class check drops an ambulance box when another vehicle class overlaps it with similar confidence (it dropped nothing on the demo footage).
3. A **persistence check**: the ambulance must appear in at least 4 of the last 8 detections in the same area.

Informal result on four looping clips, about 13 minutes, where only Lane 4 contains an ambulance:

| | Ambulance boxes | Dropped by confidence | Confirmed |
|---|---:|---:|---:|
| Lanes 1 to 3 (no ambulance) | 1,230 | 1,032 | **0** |
| Lane 4 (real ambulance) | 479 | 73 | 242 |

Caveats: these are detection counts, not ambulance passes; the clips loop, so the same vehicles return; ground truth is the assumption that only Lane 4 has an ambulance. Use `amb_report.py` to compute the figures from your own run.

## Project structure

```
Traffic AI/
├── app.py                  Flask app: video readers, shared detector, control loop, API
├── traffic_logic.py        Signal controller (pure Python, no video or Flask)
├── test_traffic_logic.py   Unit tests for the controller
├── prepare_videos.py       Converts clips to 640x360, 15 FPS (also used by uploads)
├── amb_report.py           Ambulance detection report from ambulance_log/ambulance_log.csv
├── merge_datasets.py       Merges the Roboflow exports into the 7-class dataset
├── detector.py, run_video.py   Early COCO-baseline detector and single-video runner
├── templates/index.html    Dashboard (four pages)
├── static/                 style.css, chart.umd.js (local copy, works offline)
├── models/best.pt          Trained YOLOv8n weights
├── videos_small/           Prepared demo clips (lane1.mp4 ... lane4.mp4)
├── ambulance_log/          Saved ambulance crops and CSV (created at runtime)
└── uploads/                Uploaded videos (created at runtime)
```

## Setup

Tested on Windows with Python 3.14, CPU only. No GPU is needed to run the app.

```
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics opencv-python flask
```

(`requirements.txt` lists the exact versions used.)

## Run

1. Put your four lane clips anywhere, then prepare them once (originals are not changed):
   ```
   python prepare_videos.py "data/videos/lane1.mp4" "data/videos/lane2.mp4" "data/videos/lane3.mp4" "data/videos/lane4.mp4"
   ```
2. Put the trained weights at `models/best.pt`.
3. Start the app and open **http://127.0.0.1:5000**:
   ```
   python app.py
   ```

The app listens on `127.0.0.1` only. For the best speed, plug in the charger and use Windows **Best performance** mode.

## Dashboard

| Page | Contents |
|---|---|
| **Live monitor** | Summary cards, a junction view with live lamps, four lane cards with detection boxes, countdown, density and class chips |
| **Analytics** | Density per lane over time, class breakdown, green time per cycle (red bars are ambulance overrides), cycle log |
| **Events & ambulance** | Timeline of signal changes and ambulance events, plus a crop and confidence for each confirmed ambulance detection |
| **How it works** | Pipeline, live green-time formula, ambulance rule, vehicle weights, model results, limitations |

Other controls: **Simulate ambulance** per lane (a demo aid, logged as DEMO), **Upload video** per lane (converted in the background, first 3 minutes used, `.mp4 .avi .mov .mkv`, up to 300 MB), **Reset demo clips**, and **Fullscreen**.

## Signal logic

Defined in `traffic_logic.py`:

| Setting | Value |
|---|---|
| Minimum / maximum green | 10 s / 60 s |
| Green time | `MIN_GREEN + K x score`, `K = 1.5`, clamped |
| Orange | 3 s |
| Starvation guard | a lane waiting more than 120 s is served next |
| Ambulance confirmation | seen in 3 of the last 5 updates for a lane |
| Ambulance hold | green kept for 4 s after the ambulance was last confirmed |

The density score is the sum of `count x weight` per class. The weights are approximate passenger-car-unit values and should be replaced with the IRC:106 values before the numbers are quoted as final.

## Settings you can change (top of `app.py`)

| Setting | Default | Meaning |
|---|---|---|
| `IMGSZ`, `CONF` | 640, 0.30 | Detector input size and confidence |
| `AMB_CONF` | 0.70 | Minimum confidence for an ambulance box |
| `AMB_HIST_N`, `AMB_HIST_MIN` | 8, 4 | Persistence check: seen in at least 4 of the last 8 detections |
| `AMB_NEAR` | 2.0 | "Same area" distance, in box sizes |
| `AMB_STICKY` | 1.5 s | Keep the ambulance flag on after the last confirmed detection |
| `MAX_UPLOAD_MB`, `MAX_UPLOAD_SECONDS` | 300, 180 | Upload limits |

`http://127.0.0.1:5000/debug_amb` shows, per lane, how many ambulance boxes were seen, dropped by each filter, and confirmed.

## Tests and evaluation

```
python -m unittest -v
```

Reproduce the test-split evaluation (needs `data_local.yaml` pointing at the merged dataset):

```
yolo detect val model=models/best.pt data=data_local.yaml split=test imgsz=640 device=cpu plots=True
```

Ambulance report from a live run (`--confirmed-only` keeps only detections that passed the persistence check):

```
python amb_report.py
```

## Dataset

Merged from four Roboflow and Kaggle sources (an ambulance set and three Indian vehicle sets) into seven classes.
Bike maps to `two_wheeler`, Auto-Rickshaw and Toto map to `auto`, HCV maps to `truck`; cycles are excluded.
The training scan found 10,453 train, 1,066 validation and 506 test images. Original datasets were kept unchanged; orphan label files were left out of the merged copy. Two mislabelled ambulance samples (originally LCV) were corrected by hand.

## Limitations

- CPU only: each lane is analysed about once or twice a second, so boxes can trail fast vehicles.
- The model is trained mostly on daytime footage; night, rain and unusual camera angles were not tested.
- The ambulance class has limited training data and can confuse white vehicles with ambulances; the filters above reduce this but do not remove it. The override starts roughly 2 to 3 seconds after the ambulance appears.
- The demo clips are short and loop, so the same vehicles return.
- Vehicle weights are approximate, and an adaptive-versus-fixed-timer comparison has not been measured.
- Counts are not exact. Compare system counts against hand counts on sample frames before quoting a counting error.

## Licences and credits

- Ultralytics YOLOv8 is licensed under **AGPL-3.0**.
- Check the licence of every dataset and every video clip you use, and credit the sources.
- Charts use Chart.js (MIT), bundled locally in `static/`.