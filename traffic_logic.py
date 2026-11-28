"""traffic_logic.py - adaptive signal controller (pure Python: no video, no Flask).

Time is passed in (`now`, in seconds) so the logic is easy to unit-test and
can be driven by the real clock later.

Typical use:
    logic = TrafficLogic(4)
    logic.update_lane(0, {"car": 5, "bus": 1}, ambulance=False, now=t)   # per lane, ~1x/sec
    status = logic.tick(now=t)                                            # once per second
"""
from collections import deque

# ---- tunable settings (all constants live here; Phase 5 evaluation will tune them) ----
MIN_GREEN = 10          # seconds
MAX_GREEN = 60
K = 1.5                 # extra green seconds per unit of density score
ORANGE_TIME = 3
MAX_WAIT = 120          # a lane waiting longer than this is served next (starvation guard)
AMBULANCE_WINDOW = 5    # look at the last N updates for a lane ...
AMBULANCE_CONFIRM = 3   # ... and require this many "ambulance seen" to confirm
AMBULANCE_HOLD = 4      # keep green this many seconds after the ambulance was last confirmed

# PLACEHOLDER weights (passenger car units). Replace with the IRC:106 values and cite them.
PCU = {"two_wheeler": 0.5, "auto": 1.0, "car": 1.0,
       "lcv": 1.5, "bus": 2.0, "truck": 2.0, "ambulance": 1.0}


def density_score(counts):
    """Weighted density: sum of count * PCU weight (unknown classes count as 1.0)."""
    return sum(n * PCU.get(name, 1.0) for name, n in counts.items())


def green_time(score):
    return max(MIN_GREEN, min(MAX_GREEN, MIN_GREEN + K * score))


class TrafficLogic:
    def __init__(self, num_lanes=4):
        self.n = num_lanes
        self.counts = [{} for _ in range(num_lanes)]
        self.scores = [0.0] * num_lanes
        self.amb_history = [deque(maxlen=AMBULANCE_WINDOW) for _ in range(num_lanes)]
        self.last_served = [0.0] * num_lanes
        self.phase = None            # None -> "GREEN" -> "ORANGE" -> (next lane) "GREEN" ...
        self.current = None          # lane that is green/orange
        self.phase_start = 0.0
        self.duration = 0.0
        self.next_lane = None        # set when an ambulance forces the next green
        self.override = False        # True while the current green is an ambulance override
        self.started = False
        self.cycle_log = []          # one dict per finished green phase (saved to SQLite later)
        self._snapshot = {}

    # ---- input ------------------------------------------------------------------
    def update_lane(self, lane, counts, ambulance=False, now=None):
        self.counts[lane] = dict(counts)
        self.scores[lane] = density_score(counts)
        self.amb_history[lane].append(bool(ambulance))

    # ---- decisions --------------------------------------------------------------
    def _confirmed_ambulance_lane(self):
        best, best_hits = None, 0
        for i, hist in enumerate(self.amb_history):
            hits = sum(hist)
            if hits >= AMBULANCE_CONFIRM and hits > best_hits:
                best, best_hits = i, hits
        return best

    def _pick_next(self, now):
        candidates = [i for i in range(self.n) if i != self.current] or [0]
        starved = [i for i in candidates if now - self.last_served[i] > MAX_WAIT]
        if starved:
            return max(starved, key=lambda i: now - self.last_served[i])
        return max(candidates, key=lambda i: (self.scores[i], now - self.last_served[i]))

    def _start_green(self, lane, now, override=False):
        self.current, self.phase, self.phase_start = lane, "GREEN", now
        self.override = override
        self.next_lane = None
        self.duration = AMBULANCE_HOLD if override else green_time(self.scores[lane])
        self._snapshot = {"score": self.scores[lane], "counts": dict(self.counts[lane])}

    def _to_orange(self, now):
        self.cycle_log.append({
            "lane": self.current, "start": self.phase_start, "green_seconds": now - self.phase_start,
            "score": self._snapshot.get("score", 0.0), "counts": self._snapshot.get("counts", {}),
            "ambulance_override": self.override})
        self.phase, self.phase_start = "ORANGE", now

    def _to_red_and_next(self, now):
        self.last_served[self.current] = now
        if self.next_lane is not None:
            self._start_green(self.next_lane, now, override=True)
        else:
            self._start_green(self._pick_next(now), now)

    # ---- main loop (call about once per second) ---------------------------------
    def tick(self, now):
        if not self.started:
            self.started = True
            self.last_served = [now] * self.n
            self._start_green(self._pick_next(now), now)
            return self.status(now)

        amb = self._confirmed_ambulance_lane()
        if amb is not None:
            elapsed = now - self.phase_start
            if self.phase == "GREEN" and self.current == amb:
                self.duration = max(self.duration, elapsed + AMBULANCE_HOLD)  # keep green while visible
                self.override = True
            elif self.phase == "GREEN":
                self.next_lane = amb          # cut the current green short, via a safe orange
                self._to_orange(now)
            elif self.phase == "ORANGE":
                self.next_lane = amb

        elapsed = now - self.phase_start
        if self.phase == "GREEN" and elapsed >= self.duration:
            self._to_orange(now)
        elif self.phase == "ORANGE" and elapsed >= ORANGE_TIME:
            self._to_red_and_next(now)
        return self.status(now)

    # ---- output -----------------------------------------------------------------
    def status(self, now):
        limit = self.duration if self.phase == "GREEN" else ORANGE_TIME
        return {
            "phase": self.phase,
            "current_lane": self.current,
            "lights": [self.phase if i == self.current else "RED" for i in range(self.n)],
            "remaining": max(0, round(limit - (now - self.phase_start))),
            "scores": list(self.scores),
            "counts": [dict(c) for c in self.counts],
            "ambulance_lane": self._confirmed_ambulance_lane(),
            "override": self.override,
        }