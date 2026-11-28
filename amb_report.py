"""Ambulance detection report from ambulance_log/ambulance_log.csv.
Ground truth: only --truth-lane really contains an ambulance; detections in other lanes are false positives.

    python amb_report.py                       # all rows
    python amb_report.py --confirmed-only --since "2026-11-28 20:00:00"   # only rows after the last settings change

NOTE: the app saves at most one record per lane per 5 s, so these are samples of detections,
not per-frame counts. Use the numbers as an estimate and say so in the report.
"""
import argparse, csv
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="ambulance_log/ambulance_log.csv")
ap.add_argument("--truth-lane", type=int, default=4)
ap.add_argument("--since", default="")
ap.add_argument("--confirmed-only", action="store_true", help="only rows that passed the persistence check")
a = ap.parse_args()

rows = []
with open(a.csv, newline="") as f:
    for r in csv.reader(f):
        if a.confirmed_only and not (len(r) >= 5 and r[4] == "1"):
            continue
        if len(r) >= 3 and r[0] >= a.since:
            rows.append((r[0], int(r[1]), float(r[2]), int(r[4]) if len(r) >= 5 else None))
print(f"{len(rows)} saved detections" + (f" since {a.since}" if a.since else ""))

by = defaultdict(list)
for _, lane, c, _f in rows:
    by[lane].append(c)
print("\nLane  count  min   mean  max   verdict")
for lane in sorted(by):
    v = by[lane]
    print(f"{lane:>4}  {len(v):>5}  {min(v):.2f}  {sum(v)/len(v):.2f}  {max(v):.2f}  "
          + ("real ambulance" if lane == a.truth_lane else "all false positives"))

tp_all = [c for _, l, c, _f in rows if l == a.truth_lane]
fp_all = [c for _, l, c, _f in rows if l != a.truth_lane]
print("\nThreshold sweep (what each confidence cutoff would have kept)")
print("cutoff  real kept  false kept  precision  real kept %")
t = 0.50
while t <= 0.91:
    tp = sum(c >= t for c in tp_all); fp = sum(c >= t for c in fp_all)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / len(tp_all) if tp_all else float("nan")
    print(f" {t:.2f}   {tp:>8}  {fp:>10}  {prec:>9.2f}  {rec:>10.0%}")
    t += 0.05

# ---- persistence check: only rows written by the new version have the 5th column ----
new = [r for r in rows if r[3] is not None]
if new:
    print(f"\nPersistence check (rows from the new version only: {len(new)} rows, from {new[0][0]})")
    print("Lane  candidates  confirmed  confirmed %")
    cand = defaultdict(int); conf = defaultdict(int)
    for _, lane, _c, flag in new:
        cand[lane] += 1; conf[lane] += flag
    for lane in sorted(cand):
        print(f"{lane:>4}  {cand[lane]:>10}  {conf[lane]:>9}  {conf[lane]/cand[lane]:>10.0%}"
              + ("   (real ambulance)" if lane == a.truth_lane else "   (false positives)"))
    rc = cand[a.truth_lane]; rk = conf[a.truth_lane]
    fc = sum(v for k, v in cand.items() if k != a.truth_lane); fk = sum(v for k, v in conf.items() if k != a.truth_lane)
    print(f"\nReal ambulance:  {rk} of {rc} saved candidates confirmed ({rk/rc:.0%})" if rc else "")
    print(f"False alarms:    {fk} of {fc} saved candidates confirmed; {fc-fk} removed ({(fc-fk)/fc:.0%})" if fc else "")
    print(f"Precision of CONFIRMED detections: {rk/(rk+fk):.2f}" if rk + fk else "No confirmed detections.")
    print("(Counts are samples: the app saves at most one record per lane per 5 s.)")