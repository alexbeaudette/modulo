"""Chapter 7 register. All joins use recorder time in seconds from bag start."""
import argparse
import csv
import gzip
import json
import math
import re
import statistics
import struct
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path

NAN = math.nan
SESSION = "state controller planner map trailer mode message max_speed_mps"
XYZ = "x y yaw"

TOPIC_TO_SHORT = {
    "/agilex/session/status": "session",
    "/planner/status": "status",
    "/control/thesis/configuration": "config",
    "/control/thesis/diagnostic_data": "diag",
    "/planning/mission_planning/goal": "goal",
    "/planning/planner/trailer_path": "path",
    "/planning/planner/trajectory": "traj",
    "/control/command/control_cmd": "cmd",
    "/vehicle/status/steering_status": "steering",
    "/vehicle/status/velocity_status": "speed",
    "/vehicle/trailer_state": "hitch",
    "/localization/kinematic_state": "pose",
    "/vehicle/status/control_mode": "mode",
    "/safety/collision_stop/lidar": "lidar",
    "/safety/collision_stop/map": "map_stop",
    "/safety/collision_override/command": "override",
    "/initialpose": "reset",
    "/safety/pedestrian/configuration": "ped_config",
    "/safety/pedestrian/observations": "ped_obs",
    "/safety/pedestrian/decision": "ped_decision",
    "/safety/pedestrian/planner_status": "ped_planner_status",
}


def _quat_yaw(q):
    return math.atan2(
        2.0 * (q["w"] * q["z"] + q["x"] * q["y"]),
        1.0 - 2.0 * (q["y"] ** 2 + q["z"] ** 2),
    )


def _ros_pose(item):
    p, q = item["position"], item["orientation"]
    return {"x": float(p["x"]), "y": float(p["y"]), "yaw": _quat_yaw(q)}


def _normalize_payload(short_key, payload):
    if not isinstance(payload, dict):
        return payload
    if short_key in ("pose", "reset") and "pose" in payload:
        inner = payload["pose"]
        if isinstance(inner, dict) and "pose" in inner:
            inner = inner["pose"]
        if isinstance(inner, dict) and "position" in inner and "orientation" in inner:
            return _ros_pose(inner)
    elif short_key == "goal" and "pose" in payload:
        inner = payload["pose"]
        if isinstance(inner, dict) and "position" in inner and "orientation" in inner:
            return _ros_pose(inner)
    elif short_key == "path" and "poses" in payload:
        return [_ros_pose(pt["pose"]) for pt in payload["poses"]]
    elif short_key == "traj" and "points" in payload:
        return [{**_ros_pose(pt["pose"]), "v": float(pt.get("longitudinal_velocity_mps", 0.0))}
                for pt in payload["points"]]
    elif short_key == "cmd" and "lateral" in payload and "longitudinal" in payload:
        return {
            "steering_rad": float(payload["lateral"]["steering_tire_angle"]),
            "velocity_mps": float(payload["longitudinal"]["velocity"]),
        }
    elif short_key == "steering" and "steering_tire_angle" in payload:
        return {"steering_rad": float(payload["steering_tire_angle"])}
    elif short_key == "speed" and "longitudinal_velocity" in payload:
        return {"velocity_mps": float(payload["longitudinal_velocity"])}
    elif short_key == "mode" and "mode" in payload and "data" not in payload:
        return {"data": payload["mode"]}
    elif short_key == "status" and "data" in payload:
        return payload["data"]
    return payload


def fields(value, names):
    if isinstance(value, dict):
        return value
    return dict(zip(names.split(), value if isinstance(value, (list, tuple)) else [value]))


def number(x):
    try:
        return float(x) if math.isfinite(float(x)) else NAN
    except (TypeError, ValueError):
        return NAN


def causal_lookup(query_t, src_t, src_val, max_age_s=0.25):
    i = bisect_right(src_t, query_t) - 1
    return src_val[i] if i >= 0 and query_t - src_t[i] <= max_age_s else NAN


def bracketed_interp(query_t, src_t, src_val, max_gap_s=0.25):
    i = bisect_left(src_t, query_t)
    if i < len(src_t) and src_t[i] == query_t:
        return src_val[i]
    if not i or i == len(src_t):
        return NAN
    gap = src_t[i] - src_t[i-1]
    if gap > max_gap_s:
        return NAN
    return src_val[i-1] + (src_val[i] - src_val[i-1]) * (query_t - src_t[i-1]) / gap


def channels(b):
    c = defaultdict(list)
    start_ns = b.get("start_ns")
    if not start_ns:
        all_ts = [r[0] for rows in b["channels"].values() for r in rows]
        start_ns = min(all_ts) if all_ts else 0
    for k, rows in b["channels"].items():
        short = TOPIC_TO_SHORT.get(k, k)
        norm = [((r[0] - start_ns) / 1e9, _normalize_payload(short, r[4])) for r in rows]
        norm.sort(key=lambda item: item[0])
        c[short] = norm
    return c


def series(rows, key):
    return ([t for t, p in rows], [number(fields(p, key).get(key)) for t, p in rows])


def flatten(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (dict, list)):
                yield from flatten(v)
            else:
                yield k.lower(), v
    elif isinstance(d, list):
        for item in d:
            yield from flatten(item)


def state(p):
    s = str(fields(p, SESSION).get("state")).upper()
    return {"0":"IDLE", "1":"STARTING", "2":"OBSERVING", "3":"ENGAGED",
            "4":"STOPPING", "6":"RECORDING", "7":"MAPPING"}.get(s, s)


def inventory(b, c):
    sessions = [fields(p, SESSION) for _, p in c["session"]]
    cfg = defaultdict(list)
    for topic in ("config", "ped_config"):
        for _, p in c[topic]:
            for k, v in flatten(p):
                cfg[k].append(v)

    def resolve(*keys):
        for k in keys:
            values = [s.get(k) for s in sessions] + cfg[k]
            unique = list(dict.fromkeys(str(v) for v in values if v is not None and v != ""))
            if unique:
                return "|".join(unique)
        return ""

    uid = b.get("uid") or "__".join(Path(b.get("bag", "")).parts)
    files = b.get("files") or b.get("mcap_sha256") or {}
    counts = b.get("counts") or b.get("expected_topic_counts") or {}
    row = {
        "uid": uid,
        "bag": b.get("bag", ""),
        "start_ns": b.get("start_ns", 0),
        "duration_s": b.get("duration_s", 0.0),
        "metadata_sha256": b.get("metadata_sha256", ""),
        "group_hint": b.get("group_hint", b.get("group", "")),
    }
    row.update(files=json.dumps(files, sort_keys=True), controller=resolve("controller"),
               planner=resolve("planner"), trailer=resolve("trailer","trailer_enabled"),
               map=resolve("map","map_id","map_name","map_path"), map_hash=resolve("map_sha256","map_hash"),
               max_speed_mps=resolve("max_speed_mps","speed_cap_mps"))
    for key, aliases in {"L1":"l1 l1_m truck_wheelbase wheelbase",
                         "L1c":"l1c l1c_m hitch_behind_rear_axle hitch_offset",
                         "L2":"l2 l2_m trailer_wheelbase trailer_length"}.items():
        values = sorted({(-float(x) if name in ("hitch_offset","hitch_behind_rear_axle") else float(x))
                         for name in aliases.split() for x in cfg[name]
                         if math.isfinite(number(x))})
        row[key] = "|".join(map(str, values))
    label = f"{b['bag']} {row['group_hint']} {row['controller']}".lower()
    bag_posix = str(b.get("bag", "")).replace("\\", "/")
    bag_lower = bag_posix.lower()
    bag_name = Path(bag_posix).name.lower()
    row["ped_topics"] = bool(c["ped_decision"] or c["ped_obs"] or c["ped_planner_status"])
    is_mapping = (
        "mapping" in bag_name
        or (not sessions and not c["goal"] and not c["diag"]
            and ("map" in bag_name or "parallel_park" in bag_name))
        or (any(state(s) in ("MAPPING", "RECORDING") for s in sessions)
            and not c["goal"] and not any(state(s) == "ENGAGED" for s in sessions))
    )
    flags = {
        "mapping": is_mapping,
        "pedestrian": row["ped_topics"] or "pedestrian" in bag_name,
        "All_tests": bag_lower.startswith("all_tests/"),
        "PP": bag_lower.startswith("pp/"),
    }
    row["indicators"] = "|".join(k for k,v in flags.items() if v)
    row["group"] = next((k for k,v in flags.items() if v), "additional")
    row["manoeuvre"] = re.split(r"_(?:lqr|swmpc|pp|mpc|ltv|nmpc)(?:_|$)",
                                Path(b["bag"]).name, flags=re.I)[0]
    row["lqr_underscore"] = bool(re.search(r"_LQR_\d+_(?:/|$)", b["bag"], re.I))
    return row


def audit(rows):
    keys = "duplicate_mcap duplicate_metadata overlaps lqr_variant".split()
    for r in rows:
        r.update({k:[] for k in keys})
    def hashes(r):
        return {v for k,v in json.loads(r["files"]).items() if k.lower().endswith(".mcap") and v}
    def end(r):
        return r["start_ns"] + round(r["duration_s"]*1e9)
    for a,b in combinations(rows, 2):
        checks = [hashes(a) & hashes(b), a["metadata_sha256"] and a["metadata_sha256"]==b["metadata_sha256"],
                  max(a["start_ns"],b["start_ns"]) < min(end(a),end(b)),
                  (a["lqr_underscore"] or b["lqr_underscore"]) and
                  a["bag"].rstrip("_")==b["bag"].rstrip("_")]
        for k, match in zip(keys, checks):
            if match:
                a[k].append(b["uid"])
                b[k].append(a["uid"])
    for r in rows:
        for k in keys:
            r[k] = "|".join(map(str,r[k]))


def xyz(p):
    d = fields(p, XYZ)
    return tuple(number(d.get(k)) for k in XYZ.split())


def axle(p, hitch, info):
    x,y,yaw = xyz(p)
    offset, length = abs(number(info["L1c"])), number(info["L2"])
    return (x-offset*math.cos(yaw)-length*math.cos(yaw-hitch),
            y-offset*math.sin(yaw)-length*math.sin(yaw-hitch))


def distinct(a,b):
    return math.dist(a[:2],b[:2]) > .5 or abs(math.remainder(a[2]-b[2],2*math.pi)) > math.radians(15)


def boundaries(c, end):
    start = goal = previous = stopped = None
    moving = completed = False
    mode = last_speed = None
    sustained_stop = False
    events = [(t,i,k,p) for i,k in enumerate(("reset","session","mode","status","goal","speed"))
              for t,p in c[k]]
    for t,_,k,p in sorted(events, key=lambda e:e[:2]):
        if k == "mode":
            old, mode = mode, fields(p,"data").get("data")
            if mode != 1 or old in (None,1) or start is None or goal is None:
                continue
            open_new = True
        elif k == "status":
            completed |= bool(re.search(r"\b(completed|succeeded|arrived|goal reached)\b",str(p),re.I))
            continue
        elif k == "speed":
            v = abs(number(fields(p,"velocity_mps").get("velocity_mps")))
            if v > .03:
                moving, stopped = True, None
            elif moving and v <= .03:
                if stopped is None or t-last_speed > .25:
                    stopped = t
                sustained_stop |= t-stopped >= 2
            last_speed = t
            continue
        elif k == "session":
            s = state(p)
            if previous == s:
                continue
            previous = s
            if s == "ENGAGED" and goal is not None and not completed:
                continue
            open_new = s == "ENGAGED"
        elif k == "goal":
            new = xyz(p)
            if start is not None and (goal is None or not (distinct(goal,new) or completed or sustained_stop)):
                if goal is None:
                    goal = new
                continue
            open_new = True
        else:
            open_new = False
        if start is not None and t > start:
            yield start,t,False
        start = t if open_new else None
        goal = new if k=="goal" else None
        completed = moving = sustained_stop = False
        stopped = None
    if start is not None:
        yield start,end,True


def active(p):
    return bool(fields(p,"data").get("data"))


def travel(samples):
    distances = [math.dist(a,b) for a,b in zip(samples,samples[1:])]
    return sum(distances) if distances and all(map(math.isfinite, distances)) else None


def attempts(c, info):
    hitch = series(c["hitch"],"hitch_angle")
    for i,(a,b,last) in enumerate(boundaries(c,info["duration_s"]),1):
        def within(k):
            return [p for t,p in c[k] if a <= t and (t < b or last and t <= b)]
        poses = [(t,p) for t,p in c["pose"] if a <= t and (t < b or last and t <= b)]
        diag = [fields(p,"period_ms controller_pipeline_ms deadline_missed status stop_reason cycle_error")
                for p in within("diag")]
        times = sorted(v for d in diag if not d.get("cycle_error")
                       and (v:=number(d.get("controller_pipeline_ms"))) >= 0)
        periods = [v for d in diag if (v:=number(d.get("period_ms"))) > 0]
        prior = [p for t,p in c["mode"] if t<a]
        modes = [fields(p,"data").get("data") for p in prior[-1:]+within("mode")]
        plans = [p for p in (within("path") or within("traj")) if p]
        reasons = []
        if info["group"]=="mapping":
            reasons.append("mapping_only")
        if not within("goal"):
            reasons.append("no_goal")
        if not times:
            reasons.append("no_valid_pipeline_ms")
        sessions = [state(p) for t,p in c["session"] if t<=b]
        statuses = within("status")
        yield dict(uid=info["uid"], attempt=i, t_start_s=a,t_end_s=b,duration_s=b-a,
                   goal_pub_count=len(within("goal")),replan_count=max(0,sum(1 for _ in groupby(plans))-1),
                   travelled_distance_m=travel([xyz(p)[:2] for _,p in poses]),
                   trailer_distance_m=travel([axle(p,causal_lookup(t,*hitch),info) for t,p in poses]),
                   n_total_diag=len(diag),n_valid_pipeline_ms=len(times),
                   median_ms=statistics.median(times) if times else None,
                   p95_ms=times[math.ceil(.95*len(times))-1] if times else None,
                   max_ms=max(times,default=None),period_ms=statistics.median(periods) if periods else None,
                   deadline_misses=sum(bool(d.get("deadline_missed")) for d in diag),
                   mode_drops=sum(x==1 and y!=1 for x,y in zip(modes,modes[1:])),
                   interventions=sum(map(active,within("override"))),
                   lidar_stops=sum(map(active,within("lidar"))),map_stops=sum(map(active,within("map_stop"))),
                   final_status=statuses[-1] if statuses else "",final_session=sessions[-1] if sessions else "",
                   exclusion_reason="|".join(reasons))


def sustained(speed, a, b, moving, limit, seconds):
    ts, vs = speed
    first = prev = None
    for i in range(bisect_left(ts,a),bisect_right(ts,b)):
        t,v = ts[i],vs[i]
        if not math.isfinite(v) or (abs(v)>limit)!=moving:
            first = None
        else:
            if first is None or t-prev > .2+1e-9:
                first = t
            if t-first >= seconds-1e-9:
                return first
        prev = t


def integrate(speed,a,b):
    if b is None:
        return None
    ts,vs = speed
    points = [a]+ts[bisect_right(ts,a):bisect_left(ts,b)]+[b]
    values = [abs(bracketed_interp(t,ts,vs,.200000001)) for t in points]
    if not all(map(math.isfinite,values)):
        return None
    total = 0.
    for i,t in enumerate(points[1:]):
        dt = t-points[i]
        if dt > .200000001:
            return None
        total += dt*(values[i]+values[i+1])/2
    return total


def intervals(rows, predicate, end):
    start = None
    for i,(t,p) in enumerate(rows):
        if predicate(p):
            if start is None:
                start = i
        elif start is not None:
            yield rows[start:i],t,False
            start = None
    if start is not None:
        yield rows[start:],end,True


def deviation(point, path):
    best = math.inf
    for a,b in zip(path,path[1:]):
        dx,dy = b[0]-a[0],b[1]-a[1]
        u = ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/(dx*dx+dy*dy or 1)
        u = max(0,min(1,u))
        best = min(best,math.dist(point,(a[0]+u*dx,a[1]+u*dy)))
    return best


def replans(c, decisions, info, speed, limit, seconds):
    events = [(t,d.get("replan_generation"),d.get("replan_state")) for t,d in decisions]
    for t,p in c["ped_planner_status"]:
        d = fields(p,"generation state")
        events.append((t,d.get("generation"),d.get("state",d.get("status"))))
    records = {}
    for t,g,s in sorted(events,key=lambda e:e[0]):
        s = str(s).lower()
        if g is None or s in ("idle","","none"):
            continue
        r = records.setdefault(str(g),dict(uid=info["uid"],generation=g,first_s=t,outcome=s))
        s = {"requested":"request","failed":"rejected","timed_out":"timeout"}.get(s,s)
        if s in ("request","accepted","rejected","timeout"):
            r.setdefault(s+"_s",t)
            if s!="request":
                r["outcome"] = s
    rows = list(records.values())
    hitch = series(c["hitch"],"hitch_angle")
    for i,r in enumerate(rows):
        if "accepted_s" not in r:
            continue
        a = r["accepted_s"]
        b = rows[i+1]["first_s"] if i+1<len(rows) else info["duration_s"]
        move = sustained(speed,a,b,True,limit,seconds)
        stall = sustained(speed,move if move is not None else a,b,False,limit,seconds)
        while stall is not None:
            restart = sustained(speed,stall,b,True,limit,seconds)
            if restart is None:
                break
            stall = sustained(speed,restart,b,False,limit,seconds)
        statuses = [(t,str(p).lower()) for t,p in c["status"] if a<=t<b]
        completed = any("goal reached" in s or "completed" in s for _,s in statuses)
        reported = [t for t,s in statuses if "stall" in s]
        if reported:
            stall = reported[-1]
        if completed and not reported:
            stall = None
        paths = [(t,p) for t,p in c["path"] if max(r["first_s"]-.25,a-.25)<=t<b and p]
        errors = []
        if paths:
            t0,path = paths[0]
            r["path_s"] = t0
            path = [xyz(p)[:2] for p in path]
            for t,p in c["pose"]:
                if max(t0,a)<=t<b:
                    point = axle(p,causal_lookup(t,*hitch),info)
                    if all(map(math.isfinite,point)) and len(path)>1:
                        errors.append(deviation(point,path))
        error = max(errors,default=None)
        off = (error is not None and error>.5) or any(re.search(r"off[ _-]?path",s) for _,s in statuses)
        r.update(motion_s=move,stall_s=stall,max_deviation_m=error,
                 path_execution=bool(errors and min(errors)<=.5 and move is not None) if errors else None,
                 off_path=off if errors or off else None,
                 outcome="completed" if completed else "stalled" if stall is not None else "off_path" if off else
                         "executing" if errors and move is not None else
                         "moving_unverified" if move is not None else "accepted_unverified")
    return rows


def pedestrian(c,info,limit=.03,seconds=.5):
    end,uid = info["duration_s"],info["uid"]
    speed = series(c["speed"],"velocity_mps")
    rows = [(t,fields(p,"state source_fresh nominal_conflict reason")) for t,p in c["ped_decision"]]
    def label(d):
        return str(d.get("state","UNKNOWN")).upper()
    def unavailable(d):
        return d.get("source_fresh") is False
    outages = [dict(uid=uid,t_start_s=group[0][0],t_end_s=b,duration_s=b-group[0][0],
                    sample_count=len(group),right_censored=tail)
               for group,b,tail in intervals(rows,unavailable,end)]
    groups = list(intervals(rows,lambda d:label(d)!="CRUISE",end))
    episodes = []
    for i,(group,b,tail) in enumerate(groups):
        a = group[0][0]
        until = groups[i+1][0][0][0] if i+1<len(groups) else end
        brake = next((t for t,d in group if label(d)=="BRAKING"),None)
        rest = sustained(speed,brake if brake is not None else a,b,False,limit,seconds)
        resume = sustained(speed,rest+seconds if rest is not None else b,until,True,limit,seconds)
        distance = integrate(speed,brake,rest) if brake is not None else None
        def stops(k):
            return sum(active(p) for t,p in c[k] if a<=t<b or tail and t==b)
        episodes.append(dict(uid=uid,episode=i+1,t_start_s=a,t_end_s=b,duration_s=b-a,
            states=">".join(k for k,_ in groupby(label(d) for t,d in group)),
            right_censored=tail,nominal_conflict=any(d.get("nominal_conflict") for t,d in group),
            outage_samples=sum(unavailable(d) for t,d in group),
            outage_intervals=sum(o["t_start_s"]<b and o["t_end_s"]>a for o in outages),
            lidar_stops=stops("lidar"),map_stops=stops("map_stop"),braking_s=brake,
            rest_s=rest,resumed_s=resume,braking_distance_m=distance,
            distance_censored=brake is not None and distance is None))
    times = [t for t,d in rows]
    sync = dict(t_s=times,state=[label(d) for t,d in rows])
    for key in ("nominal_conflict","source_fresh","requested_speed_mps","speed_limit_mps","replan_generation"):
        sync[key] = [number(d.get(key)) for t,d in rows]
    for k,key in (("speed","velocity_mps"),("lidar","data"),("map_stop","data"),
                  ("override","data"),("hitch","hitch_angle"),("steering","steering_rad"),("mode","data")):
        src = series(c[k],key)
        sync[k] = [causal_lookup(t,*src) for t in times]
    for k,names in (("pose",XYZ),("cmd","steering_rad velocity_mps")):
        for key in names.split():
            src = series([(t,fields(p,names)) for t,p in c[k]],key)
            sync[k+"_"+key] = [causal_lookup(t,*src) for t in times]
    return episodes,outages,replans(c,rows,info,speed,limit,seconds),sync


def write_npz(path,arrays):
    """Write one-dimensional NPY v1 arrays without requiring NumPy on the recorder."""
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        for key,values in arrays.items():
            if key=="state":
                width = max(map(len,values),default=1) or 1
                dtype = f"<U{width}"
                data = "".join(v.ljust(width,"\0") for v in values).encode("utf-32le")
            else:
                dtype = "<f8"
                data = struct.pack(f"<{len(values)}d",*values)
            header = repr(dict(descr=dtype,fortran_order=False,shape=(len(values),))).encode()
            header += b" "*(-(11+len(header))%64)+b"\n"
            z.writestr(key+".npy",b"\x93NUMPY\x01\x00"+struct.pack("<H",len(header))+header+data)


SCHEMAS = {
    "bag_inventory": "uid bag start_ns duration_s metadata_sha256 files group_hint group indicators ped_topics manoeuvre controller planner trailer map map_hash max_speed_mps L1 L1c L2 lqr_underscore duplicate_mcap duplicate_metadata overlaps lqr_variant exclusion_reason",
    "attempt_register": "uid bag group manoeuvre controller planner attempt t_start_s t_end_s duration_s goal_pub_count replan_count travelled_distance_m trailer_distance_m n_total_diag n_valid_pipeline_ms median_ms p95_ms max_ms period_ms deadline_misses mode_drops interventions lidar_stops map_stops final_status final_session exclusion_reason",
    "manoeuvre_controller_matrix": "manoeuvre controller attempts eligible",
    "missing_data_report": "uid bag missing exclusion_reason",
    "pedestrian_episodes": "uid episode t_start_s t_end_s duration_s states right_censored nominal_conflict outage_samples outage_intervals lidar_stops map_stops braking_s rest_s resumed_s braking_distance_m distance_censored",
    "pedestrian_outages": "uid t_start_s t_end_s duration_s sample_count right_censored",
    "pedestrian_replans": "uid generation first_s request_s accepted_s rejected_s timeout_s path_s motion_s path_execution max_deviation_m off_path stall_s outcome",
}


def run(telemetry_dir,output_dir,stop_limit=.03,sustain_s=.5):
    out = Path(output_dir)
    folder = out/"pedestrian_npz"
    folder.mkdir(parents=True,exist_ok=True)
    tables = {name:[] for name in SCHEMAS}
    bags = tables["bag_inventory"]
    matrix = Counter()
    eligible = Counter()
    runs = []
    for file in sorted(Path(telemetry_dir).rglob("*.json.gz")):
        with gzip.open(file,"rt",encoding="utf8") as stream:
            b = json.load(stream)
        if b["schema_version"]!=2:
            raise ValueError(f"Expected telemetry schema 2 in {file}")
        c = channels(b)
        info = inventory(b,c)
        bags.append(info)
        rows = list(attempts(c,info))
        info["exclusion_reason"] = ("mapping_only" if info["group"]=="mapping" else
                                    "" if rows else "no_engagement_or_goal")
        for row in rows:
            row.update({key:info[key] for key in ("bag","group","manoeuvre","controller","planner")})
            pair = row["manoeuvre"],row["controller"]
            matrix[pair] += 1
            eligible[pair] += int(not row["exclusion_reason"])
        tables["attempt_register"].extend(rows)
        missing = [k for k in ("goal","pose","speed","diag","hitch","session") if not c[k]]
        missing += [k for k in ("controller","planner","map","map_hash","trailer","L1","L1c","L2","max_speed_mps")
                    if not info[k] or "|" in info[k]]
        if missing or info["exclusion_reason"]:
            tables["missing_data_report"].append(dict(uid=info["uid"],bag=info["bag"],missing="|".join(missing),
                                                       exclusion_reason=info["exclusion_reason"]))
        if info["ped_topics"]:
            ep,ot,rp,arrays = pedestrian(c,info,stop_limit,sustain_s)
            tables["pedestrian_episodes"].extend(ep)
            tables["pedestrian_outages"].extend(ot)
            tables["pedestrian_replans"].extend(rp)
            name = re.sub(r"[^\w.-]","_",str(info["uid"]))+".npz"
            write_npz(folder/name,arrays)
            runs.append(dict(uid=info["uid"],npz=name,episodes=len(ep),outage_intervals=len(ot),
                             outage_samples=sum(o["sample_count"] for o in ot),replans=len(rp)))
    audit(bags)
    for pair,n in sorted(matrix.items()):
        tables["manoeuvre_controller_matrix"].append(dict(manoeuvre=pair[0],controller=pair[1],
                                                          attempts=n,eligible=eligible[pair]))
    for name,rows in tables.items():
        with (out/(name+".csv")).open("w",newline="",encoding="utf8") as stream:
            writer = csv.DictWriter(stream,SCHEMAS[name].split())
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(bags=len(bags),expected_bags=65,count_matches=len(bags)==65,
                   groups=Counter(r["group"] for r in bags),attempts=sum(matrix.values()),
                   eligible=sum(eligible.values()),audit_counts={k:sum(bool(r[k]) for r in bags)
                   for k in ("duplicate_mcap","duplicate_metadata","overlaps","lqr_variant")})
    ledger = dict(runs=runs,stop_limit=stop_limit,sustain_s=sustain_s,
                  **{k:sum(r[k] for r in runs) for k in ("episodes","outage_intervals","outage_samples","replans")})
    for name,data in (("register",summary),("pedestrian_ledger",ledger)):
        (out/(name+"_summary.json")).write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-dir",required=True)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--stop-limit",type=float,default=.03)
    parser.add_argument("--sustain-s",type=float,default=.5)
    run(**vars(parser.parse_args()))
