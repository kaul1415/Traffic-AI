"""Run with:  python -m unittest -v"""
import unittest
import traffic_logic as tl
from traffic_logic import TrafficLogic


def run(logic, seconds, t0=0, densities=None, ambulance=None):
    """Advance 1 s at a time. densities={lane: counts}; ambulance=lambda t: lane or None."""
    log, t = [], t0
    for t in range(t0, t0 + seconds):
        for lane in range(logic.n):
            logic.update_lane(lane, (densities or {}).get(lane, {}), 
                              ambulance=(ambulance(t) == lane) if ambulance else False, now=t)
        log.append((t, logic.tick(t)))
    return log


class TestSignalLogic(unittest.TestCase):
    def test_green_time_is_clamped(self):
        self.assertEqual(tl.green_time(0), tl.MIN_GREEN)
        self.assertEqual(tl.green_time(10_000), tl.MAX_GREEN)
        self.assertTrue(tl.MIN_GREEN < tl.green_time(10) < tl.MAX_GREEN)

    def test_weighted_density(self):
        self.assertEqual(tl.density_score({"car": 2, "bus": 1}), 2 * tl.PCU["car"] + tl.PCU["bus"])

    def test_busiest_lane_goes_first(self):
        logic = TrafficLogic(4)
        for lane, n in enumerate([1, 2, 12, 3]):
            logic.update_lane(lane, {"car": n})
        status = logic.tick(0)
        self.assertEqual((status["current_lane"], status["phase"]), (2, "GREEN"))

    def test_green_then_orange_then_next_lane(self):
        logic = TrafficLogic(4)
        for lane, n in enumerate([1, 2, 12, 3]):
            logic.update_lane(lane, {"car": n})
        log = run(logic, 60, densities={0: {"car": 1}, 1: {"car": 2}, 2: {"car": 12}, 3: {"car": 3}})
        phases = [s["phase"] for _, s in log]
        self.assertIn("ORANGE", phases)
        self.assertIn(3, [s["current_lane"] for _, s in log])   # busiest remaining lane served next

    def test_never_two_lights_non_red(self):
        logic = TrafficLogic(4)
        log = run(logic, 600, densities={0: {"car": 4}, 1: {"car": 9}, 2: {"car": 1}, 3: {"bus": 3}})
        for _, s in log:
            self.assertLessEqual(sum(1 for x in s["lights"] if x != "RED"), 1)

    def test_starvation_guard(self):
        logic = TrafficLogic(4)
        busy = {1: {"car": 30}, 2: {"car": 30}, 3: {"car": 30}}   # lane 0 is empty
        log = run(logic, 400, densities=busy)
        first_green_lane0 = next(t for t, s in log if s["current_lane"] == 0 and s["phase"] == "GREEN")
        self.assertLessEqual(first_green_lane0, tl.MAX_WAIT + tl.MAX_GREEN + tl.ORANGE_TIME + 2)

    def test_one_noisy_frame_does_not_trigger_override(self):
        logic = TrafficLogic(4)
        log = run(logic, 30, densities={0: {"car": 9}}, ambulance=lambda t: 3 if t == 5 else None)
        self.assertFalse(any(s["override"] for _, s in log))

    def test_confirmed_ambulance_overrides_via_orange(self):
        logic = TrafficLogic(4)
        dens = {0: {"car": 15}, 1: {"car": 2}, 2: {"car": 2}, 3: {"car": 2}}
        log = run(logic, 20, densities=dens, ambulance=lambda t: 3 if t >= 6 else None)
        self.assertEqual(log[0][1]["current_lane"], 0)          # lane 0 was green first
        t_orange = next(t for t, s in log if t >= 6 and s["phase"] == "ORANGE")
        t_green3 = next(t for t, s in log if s["current_lane"] == 3 and s["phase"] == "GREEN")
        self.assertGreaterEqual(t_green3 - t_orange, tl.ORANGE_TIME)   # safe orange before switching
        self.assertLessEqual(t_green3, 6 + 3 + tl.ORANGE_TIME + 2)     # confirm (3 frames) + orange
        self.assertTrue(log[t_green3][1]["override"])

    def test_ambulance_green_held_then_normal_cycle_resumes(self):
        logic = TrafficLogic(4)
        dens = {0: {"car": 15}, 1: {"car": 2}, 2: {"car": 2}, 3: {"car": 2}}
        log = run(logic, 80, densities=dens,
                  ambulance=lambda t: 3 if 6 <= t < 40 else None)
        during = [s for t, s in log if 14 <= t < 38]
        self.assertTrue(all(s["current_lane"] == 3 and s["phase"] == "GREEN" for s in during))
        after = [s["current_lane"] for t, s in log if t >= 55]
        self.assertTrue(any(l != 3 for l in after))                    # normal cycle resumed

    def test_cycle_log_records_greens(self):
        logic = TrafficLogic(4)
        run(logic, 200, densities={0: {"car": 5}, 1: {"car": 5}, 2: {"car": 5}, 3: {"car": 5}})
        self.assertGreater(len(logic.cycle_log), 3)
        entry = logic.cycle_log[0]
        for key in ("lane", "green_seconds", "score", "counts", "ambulance_override"):
            self.assertIn(key, entry)


if __name__ == "__main__":
    unittest.main()