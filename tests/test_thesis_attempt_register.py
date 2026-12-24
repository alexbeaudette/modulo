import csv
import gzip
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.thesis_robot_results import attempt_register as ar


def bag(**streams):
    return dict(schema_version=2, uid="a", bag="All_tests/R_LQR_1", start_ns=0,
                duration_s=20, files={"bag.mcap":"abc"}, metadata_sha256="meta",
                channels={k:[[round(t*1e9),0,0,"",v] for t,v in rows]
                          for k,rows in streams.items()})


def split(**streams):
    b = bag(**streams)
    c = ar.channels(b)
    return list(ar.attempts(c,ar.inventory(b,c)))


class RegisterTests(unittest.TestCase):
    def test_goals(self):
        g = [1,2,math.pi]
        goals = [(0,g),(5,g),(9,dict(x=1,y=2,yaw=-math.pi)),(15,g)]
        only, = split(goal=goals,path=[(1,[g]),(6,[g,[2,3,0]])])
        self.assertEqual((only["goal_pub_count"],only["replan_count"]),(4,1))
        for new in ([2,2,math.pi],[1,2,0]):
            self.assertEqual(len(split(goal=goals+[(16,new)])),2)
        for extra in (dict(reset=[(7,g)]),dict(session=[(0,[3]),(6,[0]),(8,[3])]),
                      dict(status=[(7,"goal reached")])):
            self.assertEqual([r["goal_pub_count"] for r in split(goal=goals,**extra)],[2,2])

    def test_mode_and_stop(self):
        goals = [(0,[1,2,0]),(5,[1,2,0])]
        rows = split(goal=goals,mode=[(0,1),(2,0),(4,1)])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["mode_drops"],1)
        stopped = [(0,.2)] + [(i/10,0) for i in range(1,25)]
        self.assertEqual(len(split(goal=goals,speed=stopped)),2)
        self.assertEqual(len(split(goal=goals,speed=stopped[:2])),1)

    def test_completed_detour(self):
        b = bag(ped_planner_status=[(0,[1,"accepted"]),(4,[2,"failed"])],
                speed=[(i/10,0) for i in range(12)],status=[(1,"goal reached")])
        c = ar.channels(b)
        plans = ar.pedestrian(c,ar.inventory(b,c))[2]
        self.assertEqual([r["outcome"] for r in plans],["completed","rejected"])
        self.assertIsNone(plans[0]["stall_s"])

    def test_audit(self):
        b = bag()
        rows = [ar.inventory(x,ar.channels(x)) for x in (b,dict(b,uid="b",bag=b["bag"]+"_"))]
        ar.audit(rows)
        for k in ("duplicate_mcap","duplicate_metadata","overlaps","lqr_variant"):
            self.assertEqual(rows[0][k],"b")
        self.assertTrue(rows[1]["lqr_underscore"])

    def test_join(self):
        t,v = [1,1.125,2],[2,4,6]
        self.assertTrue(math.isnan(ar.causal_lookup(.99,t,v)))
        self.assertTrue(math.isnan(ar.causal_lookup(1.9,t,v)))
        self.assertEqual(ar.causal_lookup(1.12,t,v),2)
        self.assertEqual(ar.bracketed_interp(1.0625,t,v),3)
        for q in (.99,1.2,2.01):
            self.assertTrue(math.isnan(ar.bracketed_interp(q,t,v)))
        self.assertIsNone(ar.integrate((t,v),1,2))
        self.assertAlmostEqual(ar.integrate((t,v),1,1.125),.375)

    def test_geometry_and_diagnostics(self):
        b = bag(config=[(0,dict(geometry=dict(L1=.65,L1c=-.28,L2=2.82)))],
                ped_config=[(0,dict(hitch_offset=.28,trailer_wheelbase=2.82))])
        info = ar.inventory(b,ar.channels(b))
        self.assertEqual(info["L2"],"2.82")
        self.assertAlmostEqual(ar.axle([0,0,0],0,info)[0],-3.1)
        r, = split(goal=[(0,[0,0,0])],diag=[(1,[50,3,False]),(2,dict(deadline_missed=True))])
        self.assertEqual((r["n_total_diag"],r["n_valid_pipeline_ms"],r["deadline_misses"]),(2,1,1))

    def test_ledger(self):
        b = bag(ped_decision=[(0,["CRUISE",True,False]),(.1,["HOLD",False,False]),
                              (.2,["HOLD",False,False]),(.3,["DISABLED",True,False]),
                              (.4,["CLEARING",False,False]),(1.2,["CRUISE",True,False]),
                              (3,dict(state="BRAKING",nominal_conflict=True))],
                speed=[(i/10,0 if i==2 or 5<=i<=12 or i>=23 else .3) for i in range(40)],
                ped_planner_status=[(.1,[1,"requested"]),(.4,dict(generation=1,state="accepted"))],
                lidar=[(.5,True)])
        c = ar.channels(b)
        episodes,outages,plans,sync = ar.pedestrian(c,ar.inventory(b,c))
        first,second = episodes
        self.assertEqual(first["states"],"HOLD>DISABLED>CLEARING")
        self.assertFalse(first["nominal_conflict"])
        self.assertTrue(second["nominal_conflict"])
        self.assertEqual([o["sample_count"] for o in outages],[2,1])
        self.assertEqual(first["outage_samples"],3)
        self.assertEqual(first["rest_s"],.5)
        self.assertEqual(first["resumed_s"],1.3)
        self.assertEqual(first["lidar_stops"],1)
        self.assertTrue(math.isnan(sync["lidar"][1]))
        self.assertEqual(plans[0]["outcome"],"stalled")
        self.assertEqual(plans[0]["stall_s"],2.3)

    def test_synthetic_inventory(self):
        with tempfile.TemporaryDirectory(dir=".") as root:
            out = Path(root)/"register"
            for i in range(65):
                b = bag(goal=[(0,[1,0,0])],diag=[(1,[50,2,False])],
                        session=[(0,[3,"LQR","V5","yard",True])])
                b.update(uid=str(i),bag=f"All_tests/R_LQR_{i}",start_ns=i*30_000_000_000,
                         files={"data.mcap":str(i)},metadata_sha256=str(i))
                with gzip.open(Path(root)/f"{i}.json.gz","wt") as stream:
                    json.dump(b,stream)
            ar.run(root,out)
            summary = json.loads((out/"register_summary.json").read_text())
            self.assertTrue(summary["count_matches"])
            self.assertEqual(summary["eligible"],65)
            with (out/"manoeuvre_controller_matrix.csv").open() as stream:
                self.assertEqual(list(csv.reader(stream))[1:], [["R","LQR","65","65"]])

    def test_exports(self):
        with tempfile.TemporaryDirectory(dir=".") as root:
            out = Path(root)/"out"
            file = Path(root)/"test.json.gz"
            with gzip.open(file,"wt") as stream:
                json.dump(bag(ped_decision=[(0,["HOLD",False,False])]),stream)
            ar.run(root,out)
            with zipfile.ZipFile(out/"pedestrian_npz"/"a.npz") as z:
                self.assertTrue(z.read("state.npy").startswith(b"\x93NUMPY"))
                self.assertEqual(len(z.read("t_s.npy"))%64,8)
            file.unlink()
            ar.run(root,out)
            for name,keys in ar.SCHEMAS.items():
                with (out/(name+".csv")).open() as stream:
                    self.assertEqual(list(csv.reader(stream)),[keys.split()])

