import csv
import gzip
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from tools.thesis_robot_results import ch7_robot_plots as plots


class ErrorTests(unittest.TestCase):
    def test_causal_lookup(self):
        values = plots.causal_values([(3, .1), (7, .5)], [2, 3, 5, 7], float)
        self.assertTrue(math.isnan(values[0]))
        self.assertEqual(values[1:], [.1, .1, .5])

    def test_gear_split(self):
        legs = plots.split_path([[0, 0, 0], [2, 0, 0], [2, 0, 0], [1, 0, 0]])
        self.assertEqual([direction for direction, _ in legs], [1, -1])
        self.assertEqual(legs[0][1][-1], legs[1][1][0])

    def test_local(self):
        path = [(0, 0, 0), (1, 0, 0)]
        for y in (0, .2, -.2):
            self.assertEqual(plots.local_error((.3, y, 0), path), (100*y, 0, 0))
        path = [(0, 0, math.pi), (1, 0, -math.pi)]
        cross, heading, _ = plots.local_error((.4, .2, -math.pi+.01), path)
        self.assertAlmostEqual(cross, -20)
        self.assertAlmostEqual(heading, math.degrees(.01))

    def test_local_branch(self):
        path = [(x, 0, 0) for x in range(12)] + [(x, .1, math.pi) for x in reversed(range(12))]
        self.assertAlmostEqual(plots.local_error((1, .1, 0), path, 0)[0], 10)

    def test_hunter(self):
        for trailer, length, rear, front, width in [(False, .65, -.15, .95, .74),
                                                     (True, 2.82, -.46, 3.215, .62)]:
            x, y = zip(*plots.corners(length, trailer))
            self.assertAlmostEqual(min(x), rear)
            self.assertAlmostEqual(max(x), front)
            self.assertAlmostEqual(max(y)-min(y), width)

    def test_cache_contract(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)/"A.json.gz"
            with gzip.open(path, "wt", encoding="utf8") as f:
                json.dump(fixture("A"), f)
            cache = plots.read_cache(path)
        start = cache["start_ns"]
        self.assertEqual(plots.window(dict(uid="A", t_start_s="1.25", t_end_s="3"), cache),
                         (start+1250000000, start+3000000000))
        channels = cache["channels"]
        self.assertEqual(plots.pose(next(plots.rows(channels, "poses"))[1]), (0, 0, 0))
        self.assertEqual(plots.split_path(next(plots.rows(channels, "trailer"))[1])[0][0], 1)
        self.assertEqual(next(plots.people(dict(people=plots.rows(channels, "people")))), (0, .4, start))
        with self.assertRaises(ValueError):
            plots.window(dict(uid="B"), cache)

    def test_labels(self):
        meta = dict(group="PP", manoeuvre="left_entry", uid="PP__A", attempt="1")
        self.assertEqual(plots.parking_labels(meta), ("left", "entry"))
        meta.update(manoeuvre="right_return")
        self.assertEqual(plots.parking_labels(meta), ("right", "return"))

    def test_episode_times(self):
        spans, events, notes = plots.pedestrian_events(
            dict(uid="D", t_start_s="2", t_end_s="6"),
            [dict(uid="D", t_start_s="1", t_end_s="3"), dict(uid="C")],
            [dict(uid="D", generation="2", accepted_s="4", outcome="accepted", path_execution="detour",
                  max_deviation_m=".52", off_path="true", stall_s="79.8")])
        self.assertEqual(spans, [(0, 1)])
        self.assertEqual(events, [(2, "g2 accepted")])
        self.assertIn("0.52 m off path stall 79.8 s", notes[0])


def fixture(uid):
    def pose(x):
        return dict(position=dict(x=x, y=0, z=0), orientation=dict(x=0, y=0, z=0, w=1))
    start = 1700000000000000123
    channels = {}
    for i in range(6):
        payloads = dict(poses=dict(header={}, pose=dict(pose=pose(i), covariance=[])), hitch=dict(hitch_angle=0),
                        speed=dict(longitudinal_velocity=int(i < 5)), steer=dict(steering_tire_angle=.02*i),
                        cmd=dict(longitudinal=dict(velocity=1.), lateral=dict(steering_tire_angle=.01*i)),
                        diag=dict(controller_pipeline_ms=None if not i else 12*i, period_ms=50),
                        people=dict(map_xy=[[i, .4]], fresh=True),
                        decision=dict(state=list(plots.STATES)[i], speed_limit_mps=.5))
        if i == 0:
            payloads.update(trailer=dict(poses=[dict(header={}, pose=pose(x)) for x in (-4, 5)]),
                            truck=dict(points=[dict(pose=pose(x), longitudinal_velocity_mps=1) for x in (0, 5)]),
                            config=dict(geometry=dict(L1=.65, L1c=-.28, L2=2.82), period_ms=50),
                            goal=dict(header={}, pose=pose(2)))
            if uid == "D":
                payloads["ped_config"] = dict(settings=dict(map_id="ped"),
                                              body=dict(hitch_offset=-.28, trailer_wheelbase=2.75))
        for key, p in payloads.items():
            channels.setdefault(plots.TOPICS[key], []).append([start+i*10**9, 0, None, "map", p])
    return dict(uid=uid, schema_version=2, reader_version="2.0", extractor_version="2.1",
                start_ns=start, duration_s=5., channels=channels)


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("matplotlib"),
                     "requires numpy and matplotlib")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plots.setup()

    def test_background(self):
        fig, ax = plots.plt.subplots()
        plots.draw_map_background(ax, (0, 8, 0, 6))
        self.assertIn(plots.CAVEAT, [t.get_text().replace("\n", " ") for t in ax.texts])
        self.assertEqual(ax.get_aspect(), 1.)
        plots.plt.close(fig)

    def test_metrics(self):
        cache = fixture("A")
        channels = cache["channels"]
        channels[plots.TOPICS["hitch"]].pop(0)
        r = plots.analyse(dict(uid="A", bag="A", controller="LQR", group="All_tests", manoeuvre="L_B_f",
                               attempt="1", t_start_s="0", t_end_s="5"), cache)
        self.assertTrue(math.isnan(r["track"][0, 0]))
        self.assertAlmostEqual(r["track"][-1, 0], 1.9)
        self.assertAlmostEqual(r["m"]["depth_cm"], -10)
        self.assertEqual(r["m"]["eligible_n"], 5)
        self.assertEqual(r["m"]["over_period_n"], 1)
        self.assertAlmostEqual(r["m"]["lateral_rms_cm"], 0)

    def test_smoke(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            def table(name, fields, rows):
                with (root/(name+".csv")).open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(fields.split())
                    writer.writerows(rows)
            table("bag_inventory", "uid bag controller group manoeuvre L1 L1c L2 duration_s",
                  [[u, u, "LQR", g, m, .65, -.28, 2.82, 5.0] for u, g, m in
                   [("A", "All_tests", "L_B_f"), ("B", "PP", "left_entry"),
                    ("C", "pedestrian", ""), ("D", "pedestrian", "")]])
            table("attempt_register", "uid attempt t_start_s t_end_s final_status n_valid_pipeline_ms",
                  [["A", 1, 0, 5, "completed", 5], ["B", 1, 0, 5, "failed", 5]])
            table("pedestrian_episodes", "uid episode t_start_s t_end_s", [["C", "E1", 1, 5], ["D", "E4", 1, 5]])
            table("pedestrian_outages", "uid t_start_s t_end_s", [["D", 1, 2]])
            table("pedestrian_replans", "uid generation first_s accepted_s outcome path_execution max_deviation_m off_path stall_s",
                  [["D", 2, 2, 3, "accepted", "detour", .52, "true", 1]])
            for uid in "ABCD":
                with gzip.open(root/(uid+".json.gz"), "wt", encoding="utf8") as f:
                    json.dump(fixture(uid), f)
            (root/"pedestrian_npz").mkdir()
            for uid in "CD":
                plots.np.savez(root/"pedestrian_npz"/(uid+".npz"), t_s=plots.np.arange(6),
                               speed=[1]*5+[0], cmd_velocity_mps=[1]*6, state=list(plots.STATES),
                               speed_limit_mps=[.5]*6, source_fresh=[True]*6)
            out = root/"out"
            plots.main(["--telemetry-dir", tmp, "--register-dir", tmp, "--output-dir", str(out)])
            for prefix in ("R2_all", "gallery/R2_nonparallel", "R3_", "R4_", "R5_", "R7_R8_", "R9_", "R_compute"):
                for ext, signature in [("pdf", b"%PDF-"), ("png", b"\x89PNG\r\n\x1a\n")]:
                    file, = out.glob(prefix+"*."+ext)
                    self.assertTrue(file.read_bytes().startswith(signature))
            self.assertEqual(json.loads((out/"manifest.json").read_text())["processed"], 4)
            with (out/"robot_attempt_tracking_metrics.csv").open() as f:
                metrics = {m["uid"]: m for m in csv.DictReader(f)}
            self.assertEqual(metrics["D"]["L2"], "2.75")
            self.assertTrue(math.isnan(float(metrics["C"]["L2"])))
            self.assertEqual(metrics["A"]["group"], "L_B_f")
