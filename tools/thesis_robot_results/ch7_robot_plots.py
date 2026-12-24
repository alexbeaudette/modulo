"""Chapter 7 robot figures. Times use log_ns. CSV windows are inclusive.
Register times are relative to the bag start. Supports mirrored bag/uid cache paths.
Map exports use ROS map.yaml in the run frame; otherwise draws bounded travelled box.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

NAN = float("nan")
GROUPS = ("L_B_f", "L_B_r", "L_B_fr", "L_R_fr")
COLORS = {"LQR": "#1f77b4", "Baseline MPC": "#ff7f0e", "Stagewise MPC": "#2ca02c"}
STYLES = dict(zip(COLORS, ("-", "-.", ":")))
STATES = dict(DISABLED="#a6acb0", CRUISE="#80c5b0", SLOWING="#f4bd59",
              BRAKING="#bf372d", HOLD="#514478", CLEARING="#78b9e5")
CAVEAT = "Exported planning basemap pending; box spans travelled region (bay walls/obstacles not shown)"
PED_MAP = {
    "truck_only_pedestrian_avoidance": "E1",
    "trailer_pedestrian_avoidance": "E2",
    "obstacle_avoidance_trailer": "E3",
    "truck_trailer_pedestrian_replan": "E4",
    "dec_1_trailer_session": "E5",
    "dec1_trailer_session_2": "E6",
}
TOPICS = dict(poses="/localization/kinematic_state", hitch="/vehicle/trailer_state",
              speed="/vehicle/status/velocity_status", steer="/vehicle/status/steering_status",
              cmd="/control/command/control_cmd", trailer="/planning/planner/trailer_path",
              truck="/planning/planner/trajectory", goal="/planning/mission_planning/goal",
              ped_config="/safety/pedestrian/configuration", config="/control/thesis/configuration",
              diag="/control/thesis/diagnostic_data", people="/safety/pedestrian/observations",
              decision="/safety/pedestrian/decision", planner="/safety/pedestrian/planner_status")


def setup():
    global np, plt, Rectangle, Patch
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": "#000000",
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.linewidth": 0.65,
        "lines.linewidth": 1.45,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dcdcdc",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def local_error(pose, path, cursor=None, window=3.0):
    """Project onto nearby segments of one gear. Positive left of body."""
    x, y, yaw = pose[:3]
    best = None
    for i, a, b in segments(path, cursor, window):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length2 = dx*dx + dy*dy
        if not length2:
            continue
        u = max(0., min(1., ((x-a[0])*dx+(y-a[1])*dy)/length2))
        ex, ey = x-a[0]-u*dx, y-a[1]-u*dy
        h = a[2]+u*math.remainder(b[2]-a[2], math.tau)
        dh = math.remainder(yaw-h, math.tau)
        score = (ex*ex+ey*ey, abs(dh))
        if best is None or score < best[0]:
            best = score, 100*(ey*math.cos(h)-ex*math.sin(h)), math.degrees(dh), i
    return best[1:] if best else (NAN, NAN, cursor)


def segments(path, cursor, window):
    if cursor is None:
        for i in range(len(path)-1):
            yield i, path[i], path[i+1]
        return
    for step in (1, -1):
        i, distance = cursor if step == 1 else cursor-1, 0.
        while 0 <= i < len(path)-1 and distance <= window:
            yield i, path[i], path[i+1]
            distance += math.dist(path[i][:2], path[i+1][:2])
            i += step


def get(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None and d[k] != "":
            return d[k]
    return default


def safe_float(val, default):
    if val is None or val == "":
        return float(default)
    s = str(val).split("|")[0].strip()
    try:
        v = float(s)
        return v if math.isfinite(v) else float(default)
    except ValueError:
        return float(default)


def pose(p):
    if isinstance(p, (list, tuple)):
        return tuple(p[:3])
    if "pose" in p:
        return pose(p["pose"])
    q = p.get("orientation")
    h = (math.atan2(2*(q["w"]*q["z"]+q["x"]*q["y"]), 1-2*(q["y"]**2+q["z"]**2))
         if q else get(p, "yaw", "yaw_rad", "psi", "heading"))
    xy = p.get("position", p)
    return xy["x"], xy["y"], float(h)


def split_path(payload):
    points = get(payload, "points", "poses", "path") if isinstance(payload, dict) else payload
    if not points:
        return []
    result = []
    for a, b in zip(points, points[1:]):
        x, y, h = pose(a)
        end = pose(b)
        delta = (end[0]-x)*math.cos(h)+(end[1]-y)*math.sin(h)
        if abs(delta) < 1e-8:
            continue
        gear = 1 if delta > 0 else -1
        if not result or result[-1][0] != gear:
            result.append((gear, [(x, y, h)]))
        result[-1][1].append(end)
    return result


def rows(channels, name):
    for t, _, _, _, p in channels.get(TOPICS[name], []):
        if isinstance(p, dict) and isinstance(p.get("data"), str):
            p = p["data"]
        if isinstance(p, str):
            p = json.loads(p)
        yield int(t), p


def causal_values(series, times, fn):
    result = []
    j, value = 0, NAN
    for t in times:
        while j < len(series) and series[j][0] <= t:
            value = fn(series[j][1])
            j += 1
        result.append(value)
    return result


def timing(values, period):
    a = np.asarray(values, float)
    a = a[np.isfinite(a) & (a >= 0)]
    stats = np.percentile(a, [50, 95, 100]) if len(a) else [NAN]*3
    return dict(period_ms=period, eligible_n=len(a), over_period_n=int(sum(a > period)),
                compute_median_ms=stats[0], compute_p95_ms=stats[1], compute_max_ms=stats[2])


def parking_labels(meta):
    if meta.get("group") != "PP":
        return "", ""
    words = re.split(r"[^a-z0-9]+", (meta.get("manoeuvre", "")+" "+meta.get("uid", "")).lower())
    side = next((s for s in ("left", "right") if s in words or s[0] in words), "")
    if any(k in words for k in ("exit", "return", "out")):
        return side, "return"
    if any(k in words for k in ("entry", "enter", "in")):
        return side, "entry"
    return side, {"1": "entry", "2": "return"}.get(str(meta.get("attempt", "")), "entry")


def normalize_controller(raw_name):
    s = str(raw_name or "").lower()
    if "lqr" in s:
        return "LQR"
    if "base" in s or "regular" in s or ("mpc" in s and "new" not in s and "stage" not in s and "sw" not in s):
        return "Baseline MPC"
    if any(k in s for k in ("stage", "new_mpc", "new", "swmpc")):
        return "Stagewise MPC"
    return raw_name or "Unknown"


def read_cache(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def resolve_cache(telemetry_dir, meta):
    bag = str(meta.get("bag", "")).replace("\\", "/")
    uid = meta["uid"]
    for cand in (telemetry_dir / (bag + ".json.gz"), telemetry_dir / (uid + ".json.gz")):
        if cand.is_file():
            return cand
    matches = list(telemetry_dir.rglob(Path(bag).name + ".json.gz")) if bag else []
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Telemetry cache not found for {uid} ({bag}) under {telemetry_dir}")


def window(meta, cache):
    if cache["schema_version"] != 2 or cache["uid"] != meta["uid"]:
        raise ValueError(f"Unexpected cache for {meta['uid']}")
    return tuple(int(cache["start_ns"])+round(float(meta[k])*1e9)
                 for k in ("t_start_s", "t_end_s"))


def analyse(meta, cache):
    start, end = window(meta, cache)
    data = {k: sorted(rows(cache["channels"], k), key=lambda r: r[0]) for k in TOPICS}
    def inside(k):
        return [(t, p) for t, p in data[k] if start <= t <= end]
    pose_rows = inside("poses")
    if not pose_rows:
        return None
    epoch, raw = zip(*pose_rows)
    times = (np.array(epoch)-start)*1e-9
    truck = np.array(list(map(pose, raw)), float)
    episode = get(meta, "episode_id", "episode", default="")
    attached = episode != "E1"
    if str(meta.get("trailer", "")).lower() == "false":
        attached = False
    config = dict(meta)
    for stamp, p in data["config"]:
        if stamp > end:
            break
        if isinstance(p, dict):
            config.update(p)
            for key in ("geometry", "vehicle", "ped_config"):
                if isinstance(p.get(key), dict):
                    config.update(p.get(key))
    stopped_speed = .02
    for stamp, p in data["ped_config"]:
        if stamp > end:
            break
        if not isinstance(p, dict):
            continue
        body = p.get("body", {})
        policy = p.get("settings", {}).get("policy", {})
        stopped_speed = float(policy.get("stopped_speed_mps", stopped_speed))
        if attached and episode:
            if body.get("hitch_offset") is not None:
                config["L1c"] = -abs(float(body["hitch_offset"]))
            if body.get("trailer_wheelbase"):
                config["L2"] = body["trailer_wheelbase"]
        if p.get("settings", {}).get("map_id"):
            config["map"] = p["settings"]["map_id"]
    l1 = safe_float(get(config, "L1", "l1", default=.65), .65)
    c = -abs(safe_float(get(config, "L1c", "l1c", default=-.28), -.28))
    l2 = safe_float(get(config, "L2", "l2", default=2.75 if episode else 2.82),
                    2.75 if episode else 2.82)
    def channel(k, fn):
        return np.asarray(causal_values(data[k], epoch, fn), float)
    gamma = channel("hitch", lambda p: get(p, "hitch_angle", "gamma", "gamma_rad"))
    track = truck.copy()
    if attached:
        track[:, 2] -= gamma
        for i, fn in enumerate((np.cos, np.sin)):
            track[:, i] += c*fn(truck[:, 2])-l2*fn(track[:, 2])
    speed = channel("speed", lambda p: get(p, "longitudinal_velocity", "velocity_mps", "speed_mps"))
    steer = np.degrees(channel("steer", lambda p: get(p, "steering_tire_angle", "steering_rad")))
    cmd = channel("cmd", lambda p: get(p.get("longitudinal", p), "velocity", "speed_mps"))
    angle = np.degrees(channel("cmd", lambda p: get(p.get("lateral", p), "steering_tire_angle", "steering_rad")))
    refs = [(t, split_path(p)) for t, p in data["trailer" if attached else "truck"] if t <= end]
    errors = np.full((len(times), 2), NAN)
    j = leg = gear = changes = 0
    pending = True
    cursor, route = None, []
    for i, (t, point, v) in enumerate(zip(epoch, track, speed)):
        while j < len(refs) and refs[j][0] <= t:
            if route != refs[j][1]:
                route, leg, cursor, pending = refs[j][1], 0, None, True
            j += 1
        if abs(v) > .02 and gear != np.sign(v):
            changes += int(bool(gear))
            gear = np.sign(v)
            cursor, pending = None, True
        if not route or not np.isfinite(point).all():
            continue
        if pending and gear:
            if gear != route[leg][0] and leg+1 < len(route):
                leg, cursor = leg+1, None
            pending = False
        if gear and gear != route[leg][0]:
            continue
        errors[i, 0], errors[i, 1], cursor = local_error(point, route[leg][1], cursor)
    goals = [pose(p) for t, p in data["goal"] if t <= end]
    goal = goals[-1] if goals else (NAN,)*3
    dx, dy, dh = track[-1]-goal
    co, si = math.cos(goal[2]), math.sin(goal[2])
    ds = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1)
    weights = (np.r_[0, ds]+np.r_[ds, 0])/2
    valid = np.isfinite(errors[:, 0]) & (weights > 0)
    w, e = weights[valid], abs(errors[valid])
    rms = np.sqrt(np.average(e**2, axis=0, weights=w)) if len(w) else [NAN]*2
    order = np.argsort(e[:, 0])
    p95 = e[order[min(len(order)-1, np.searchsorted(np.cumsum(w[order]), .95*w.sum()))], 0] if len(w) else NAN
    delta = np.diff(steer[np.isfinite(steer)])
    signs = np.sign(delta[delta != 0])
    diag = [p for _, p in inside("diag") if isinstance(p, dict)]
    raw_ctrl = get(meta, "controller", "controller_name", default=get(config, "controller",
                   default=diag[0].get("controller", "") if diag else ""))
    if not raw_ctrl:
        raw_ctrl = meta.get("uid", "")
    controller = normalize_controller(raw_ctrl)
    period = safe_float(get(config, "period_ms", default=100 if controller == "Stagewise MPC" else 50),
                        100 if controller == "Stagewise MPC" else 50)
    compute = [safe_float(get(p, "controller_pipeline_ms", "compute_ms", default=NAN), NAN)
               for p in diag if not p.get("cycle_error")]
    periods = sorted({float(p["period_ms"]) for p in diag if p.get("period_ms")})
    if periods:
        period = periods[0]
    def peak(a):
        return float(np.nanmax(abs(a))) if np.isfinite(a).any() else NAN
    side, leg_name = parking_labels(meta)
    m = dict(uid=meta["uid"], bag=meta["bag"], attempt_id=meta["uid"]+"#"+(episode or str(meta["attempt"])),
             episode=episode, controller=controller, group=episode or meta.get("manoeuvre", ""),
             register_group=meta["group"], map=config.get("map", ""), side=side, leg=leg_name,
             outcome=get(meta, "final_status", "final_session", default="unclassified"),
             exclusion_reason=meta.get("exclusion_reason", ""),
             t_start_s=meta["t_start_s"], t_end_s=meta["t_end_s"],
             L1=l1, L1c=c, L2=l2 if attached else NAN, duration_s=(end-start)*1e-9,
             distance_m=float(np.nansum(ds)), evaluated_m=float(w.sum()), gear_changes=changes,
             lateral_rms_cm=float(rms[0]), lateral_p95_cm=float(p95), lateral_peak_cm=peak(errors[:, 0]),
             heading_rms_deg=float(rms[1]), heading_peak_deg=peak(errors[:, 1]),
             depth_cm=float(100*(co*dx+si*dy)), lateral_cm=float(100*(-si*dx+co*dy)),
             heading_deg=math.degrees(math.remainder(dh, math.tau)), final_cm=float(100*np.hypot(dx, dy)),
             gamma_peak_deg=peak(np.degrees(gamma)) if attached else NAN,
             variation_deg=float(abs(delta).sum()) if len(delta) else NAN,
             reversals=int(np.count_nonzero(np.diff(signs))) if len(delta) else NAN,
             diagnostic_n=len(diag), **timing(compute, period))
    active = []
    for k, (_, route) in enumerate(refs):
        if k+1 < len(refs) and refs[k+1][0] <= start:
            continue
        if route and (not active or active[-1] != route):
            active.append(route)
    return dict(m=m, track=track, truck=truck, gamma=gamma, goal=goal, times=times,
                traces=(errors[:, 0], errors[:, 1], steer, speed), angle=angle, cmd=cmd,
                refs=active, compute=compute, start=start, stopped_speed=stopped_speed,
                events=[], outages=[], notes=[],
                **{k: [((t-start)*1e-9, p) for t, p in inside(k)] for k in ("people", "decision", "planner")})


def draw_map_background(ax, bounds, map_dir=None):
    """Bounds are xmin, xmax, ymin, ymax in metres. ROS image origin is lower left."""
    if "Rectangle" not in globals():
        setup()
    x, X, y, Y = bounds
    folder = Path(map_dir) if map_dir else None
    if folder and folder.is_dir():
        import yaml
        from matplotlib.transforms import Affine2D
        if "lab_T_map_oct_21" in folder.resolve().parts:
            raise ValueError("Unrelated lab map")
        info = yaml.safe_load((folder/"map.yaml").read_text())
        image = plt.imread(folder/info["image"])
        h, w = np.array(image.shape[:2])*info["resolution"]
        a, b, theta = info["origin"]
        ax.imshow(image, cmap="gray", origin="upper", extent=(0, w, 0, h),
                  transform=Affine2D().rotate(theta).translate(a, b)+ax.transData, alpha=.55)
    else:
        ax.text(.5, .01, CAVEAT.replace("; ", ";\n"), transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6, bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    ax.set(xlim=(x, X), ylim=(y, Y), aspect="equal", xlabel="x (m)", ylabel="y (m)")
    ax.add_patch(Rectangle((x, y), X-x, Y-y, fill=False, color=".35", clip_on=False))
    span = max(X - x, 1e-3)
    size = 10**math.floor(math.log10(span/4))
    u, v = x+.04*(X-x), y+.88*(Y-y)
    ax.plot([u, u+size], [v, v], "k|-", lw=2)
    ax.text(u, v, f"{size:g} m", va="bottom", fontsize=7)


def corners(length, trailer):
    width, front, rear = (.62, .395, .46) if trailer else (.74, .30, .15)
    a, b, h = -rear, length+front, width/2
    return [(a, -h), (b, -h), (b, h), (a, h), (a, -h)]


def outline(ax, p, length, color, ls="-", trailer=True):
    if np.isfinite(p).all():
        x, y, h = p
        polygon = np.array(corners(length, trailer))
        rot = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
        ax.plot(*(polygon@rot+[x, y]).T, color=color, ls=ls, lw=.85)


def footprint(ax, r, i, color):
    outline(ax, r["truck"][i], r["m"]["L1"], color, trailer=False)
    if np.isfinite(r["m"]["L2"]):
        outline(ax, r["track"][i], r["m"]["L2"], color)


def people(r):
    for t, p in r["people"]:
        if isinstance(p, dict) and p.get("map_xy"):
            for x, y in p["map_xy"]:
                yield x, y, t


def bounds(runs, padding):
    points = []
    for r in runs:
        points.extend([r["track"][:, :2], r["truck"][:, :2], [r["goal"][:2]]])
        points.extend([p[:2]] for p in people(r))
        for route in r["refs"]:
            points.extend(np.array(path)[:, :2] for _, path in route)
    xy = np.vstack(points)
    return np.column_stack((np.nanmin(xy, axis=0)-padding, np.nanmax(xy, axis=0)+padding)).ravel()


def trajectory(ax, r, detail=False):
    m = r["m"]
    color = COLORS.get(m["controller"], "#1f77b4")
    x, y = r["track"][:, :2].T
    for k, route in enumerate(r["refs"]):
        for _, path in route:
            replacement = detail and k > 0
            ax.plot(*np.array(path)[:, :2].T, "--", color="#2ca02c" if replacement else "#111111",
                    lw=1, alpha=.75, label="Replacement" if replacement else "Reference")
    ax.plot(x, y, STYLES.get(m["controller"], "-"), color=color, lw=1.6, label=m["controller"])
    good = np.flatnonzero(np.isfinite(x))
    if not len(good):
        return
    ax.plot(x[good[0]], y[good[0]], "o", color=color, ms=5, label="Start")
    if np.isfinite(r["goal"][:2]).all():
        ax.plot(*r["goal"][:2], "*", color="#111111", ms=9, label="Goal")
    ax.plot(x[good[-1]], y[good[-1]], "s", color=color, ms=4)
    for i in np.linspace(0, len(good)-2, 4, dtype=int)[1:]:
        a, b = good[max(0, i-max(1, len(good)//20))], good[i]
        ax.annotate("", (x[b], y[b]), (x[a], y[a]), arrowprops=dict(arrowstyle="->", color=color))
    indices = {good[0], good[-1]}
    if np.isfinite(r["gamma"]).any():
        indices.add(int(np.nanargmax(abs(r["gamma"]))))
    if m["episode"]:
        stopped = np.flatnonzero(abs(r["traces"][3]) <= r["stopped_speed"])
        if len(stopped):
            indices.update(stopped[np.diff(np.r_[-2, stopped]) > 1][:6])
    for i in indices:
        footprint(ax, r, i, color)


def legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    items = dict(zip(labels, handles))
    if items:
        ax.legend(items.values(), items.keys(), fontsize=7, ncol=2, loc="upper right")


def save(fig, out, name, caption=""):
    out.mkdir(parents=True, exist_ok=True)
    if caption:
        fig.text(.5, .01, caption, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .055, 1, .96))
    for ext in ("pdf", "png"):
        fig.savefig(out/f"{name}.{ext}", dpi=320, bbox_inches="tight")
    plt.close(fig)


def dots(ax, runs, key, title):
    groups = sorted({r["m"]["group"] or "Parallel" for r in runs})
    for i, group in enumerate(groups):
        for j, (controller, color) in enumerate(COLORS.items()):
            vals = [r["m"][key] for r in runs if (r["m"]["group"] or "Parallel") == group
                    and r["m"]["controller"] == controller and np.isfinite(r["m"][key])]
            if vals:
                ax.scatter(i+.23*(j-1)+np.linspace(-.075, .075, len(vals)), vals,
                           color=color, s=22, label=controller)
    ax.set_xticks(range(len(groups)), groups, rotation=15, ha="right")
    ax.set_title(title)


CAPTION = "Reconstructed trailer rear axle • Hunter footprints • circles start, squares final, stars goal"


def parking(runs, out, background):
    standard = [r for r in runs if r["m"]["group"] in GROUPS]
    parallel = [r for r in runs if r["m"]["side"] in ("left", "right")]
    if standard:
        overview, maps = plt.subplots(2, 2, figsize=(13, 10))
        for group, panel in zip(GROUPS, maps.flat):
            batch = [r for r in standard if r["m"]["group"] == group]
            if not batch:
                panel.set_visible(False)
                continue
            fig = plt.figure(figsize=(14, 8))
            grid = fig.add_gridspec(4, 2)
            ax = fig.add_subplot(grid[:, 0])
            traces = [fig.add_subplot(grid[i, 1]) for i in range(4)]
            for target in (ax, panel):
                background(target, batch)
                for r in batch:
                    trajectory(target, r)
                target.set_title(group)
                legend(target)
            inset = ax.inset_axes([.58, .1, .39, .38])
            for r in batch:
                color = COLORS.get(r["m"]["controller"], "#1f77b4")
                inset.plot(*r["track"][:, :2].T, color=color)
                inset.plot(*r["track"][-1, :2], "s", color=color)
                if np.isfinite(r["goal"][:2]).all():
                    inset.plot(*r["goal"][:2], "k*")
                for target, values in zip(traces, r["traces"]):
                    target.plot(r["times"], values, STYLES.get(r["m"]["controller"], "-"), color=color)
                for target, key in zip(traces[2:], ("angle", "cmd")):
                    target.plot(r["times"], r[key], "--", color=color, lw=.9)
            x, y = batch[0]["track"][-1, :2]
            if np.isfinite(x+y):
                inset.set(xlim=(x-.6, x+.6), ylim=(y-.6, y+.6), aspect="equal", title="Endpoint (m)")
            for target, label in zip(traces, ("Lateral (cm)", "Heading (°)", "Steering (°)", "Speed (m/s)")):
                if target != traces[0]:
                    target.sharex(traces[0])
                target.set_ylabel(label)
            traces[-1].set_xlabel("Elapsed time (s) • dashed commands")
            save(fig, out/"gallery", "R2_nonparallel_trajectories_and_traces_"+group, CAPTION)
        save(overview, out, "R2_all_tests_overview", CAPTION)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        for target, key, title in zip(axes.flat, ("lateral_rms_cm", "heading_rms_deg", "final_cm", "duration_s"),
                                      ("Lateral RMS (cm)", "Heading RMS (°)", "Final distance (cm)", "Duration (s)")):
            dots(target, standard, key, title)
        legend(axes[0, 0])
        for target in axes[1, 1:]:
            target.axis("off")
        axes[1, 1].text(0, 1, completion(standard), va="top", fontsize=8)
        save(fig, out, "R3_nonparallel_repeatability")
    if parallel:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        common = bounds(parallel, background.padding)
        for ax, (side, leg) in zip(axes.flat, ((s, l) for s in ("left", "right") for l in ("entry", "return"))):
            batch = [r for r in parallel if (r["m"]["side"], r["m"]["leg"]) == (side, leg)]
            ax.set_title(f"{side.title()} • {leg} • n={len(batch)}")
            if batch:
                background(ax, batch, common)
                for r in batch:
                    trajectory(ax, r)
                legend(ax)
        counts = Counter(r["m"]["controller"] for r in parallel)
        save(fig, out, "R4_parallel_entry_and_exit", CAPTION+"\nUneven return coverage • "+
             " / ".join(f"{k} {counts[k]}" for k in COLORS))
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        ax = axes[0, 0]
        ax.set(aspect="equal", title="Terminal pose in goal frame", xlabel="Depth (m)", ylabel="Lateral (m)")
        for r in parallel:
            m = r["m"]
            if np.isfinite(m["L2"]):
                outline(ax, (0, 0, 0), m["L2"], "black", "--")
                outline(ax, (m["depth_cm"]/100, m["lateral_cm"]/100, np.radians(m["heading_deg"])),
                        m["L2"], COLORS.get(m["controller"], "#1f77b4"))
        for target, key, title in zip(list(axes.flat)[1:],
                ("depth_cm", "lateral_cm", "heading_deg", "gamma_peak_deg", "reversals", "gear_changes", "duration_s"),
                ("Depth (cm)", "Lateral (cm)", "Heading (°)", "Peak articulation (°)", "Steering reversals", "Gear changes", "Duration (s)")):
            dots(target, parallel, key, title)
        legend(axes[0, 1])
        save(fig, out, "R5_parallel_bay_accuracy_and_effort", CAPTION.split(" • circles")[0]+" • dashed target")


def completion(batch):
    counts = Counter((r["m"]["group"], r["m"]["controller"]) for r in batch)
    done = Counter((r["m"]["group"], r["m"]["controller"]) for r in batch
                   if any(tok in str(r["m"]["outcome"]).lower() for tok in ("success", "complete", "goal reached")))
    return "Goal reached / attempted\n"+"\n".join(f"{g}   {c}   {done[g,c]}/{n}" for (g, c), n in sorted(counts.items()))


def thin_person_track(persons, min_dist=0.35, min_dt=1.5, break_dist=2.5, break_dt=3.0):
    """Split chronological (x, y, t) person reports into contiguous segments and thin markers."""
    if not persons:
        return [], []
    ordered = sorted(persons, key=lambda p: p[2])
    segments_raw = [[ordered[0]]]
    for pt in ordered[1:]:
        prev = segments_raw[-1][-1]
        if (pt[2] - prev[2]) > break_dt or math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > break_dist:
            segments_raw.append([pt])
        else:
            segments_raw[-1].append(pt)
    thinned_segments = []
    markers = []
    for seg in segments_raw:
        kept = [seg[0]]
        for pt in seg[1:-1]:
            last = kept[-1]
            if math.hypot(pt[0] - last[0], pt[1] - last[1]) >= min_dist or (pt[2] - last[2]) >= min_dt:
                kept.append(pt)
        if len(seg) > 1 and kept[-1] != seg[-1]:
            kept.append(seg[-1])
        thinned_segments.append(kept)
        markers.extend(kept)
    return thinned_segments, markers


def pedestrian(batch, out, name, background, detail=False):
    ncols = len(batch)
    width = 10.2 if ncols == 1 else max(11.4, 5.8 * ncols)
    height = 7.4 if ncols == 1 else 6.8
    fig, axes = plt.subplots(2, ncols, figsize=(width, height),
                             squeeze=False, height_ratios=(2.15, 1.0))
    for (ax, trace), r in zip(axes.T, batch):
        background(ax, [r])
        trajectory(ax, r, detail)
        episode = r["m"]["episode"]
        ax.set_title(f"{episode}: " + ("Truck only" if episode == "E1" else "Reconstructed trailer"),
                     loc="left", fontsize=10)
        legend(ax)
        persons = list(people(r))
        if persons:
            segs, kept = thin_person_track(persons)
            for seg in segs:
                if len(seg) >= 2:
                    sx, sy, _ = zip(*seg)
                    ax.plot(sx, sy, "-", color="#444444", lw=0.95, alpha=0.65, zorder=5)
                    # Add 1-2 subtle direction arrows along longer person segments
                    if len(seg) >= 4:
                        for idx in (len(seg) // 3, (2 * len(seg)) // 3):
                            if math.hypot(seg[idx][0] - seg[idx-1][0], seg[idx][1] - seg[idx-1][1]) > 0.15:
                                ax.annotate("", (seg[idx][0], seg[idx][1]), (seg[idx-1][0], seg[idx-1][1]),
                                            arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
                                            zorder=6)
            kx, ky, kt = zip(*kept)
            sc = ax.scatter(kx, ky, c=kt, cmap="viridis", s=34, edgecolors="white",
                            linewidths=0.45, zorder=7)
            cb = fig.colorbar(sc, ax=ax, label="Person elapsed time (s)", shrink=0.72, pad=0.02, aspect=22)
            cb.ax.tick_params(labelsize=7.5)
        trace.plot(r["ped_t"], r["ped_speed"], color="#1f77b4", lw=1.4, label="Measured")
        trace.plot(r["ped_t"], r["ped_cmd"], "--", color="#ff7f0e", lw=1.2, label="Command")
        decisions = r["decision"]
        if decisions:
            trace.step([t for t, _ in decisions], [p.get("speed_limit_mps") for _, p in decisions],
                       where="post", color="#000000", lw=1.25, label="Limit")
        for i, (t, p) in enumerate(decisions):
            end = decisions[i+1][0] if i+1 < len(decisions) else r["m"]["duration_s"]
            if p.get("state") in STATES:
                trace.axvspan(t, end, 0, .10, color=STATES[p["state"]], lw=0)
            if not r["outages"] and p.get("source_unavailable"):
                trace.axvspan(t, end, color=".45", alpha=.22, label="source_unavailable")
        for a, b in r["outages"]:
            trace.axvspan(a, b, color=".45", alpha=.22, label="source_unavailable")
        last_evt_t = -1e9
        evt_level = 0
        for t, label in r["events"]:
            trace.axvline(t, ls=":", color=".25", lw=0.9)
            evt_level = (evt_level + 1) % 3 if (t - last_evt_t) < max(2.2, 0.04 * r["m"]["duration_s"]) else 0
            last_evt_t = t
            trace.text(t, 0.13 + 0.25 * evt_level, label, rotation=90,
                       transform=trace.get_xaxis_transform(), fontsize=7.0, va="bottom",
                       bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.4))
        if detail:
            speed = r["traces"][3]
            stopped = abs(speed) <= r["stopped_speed"]
            starts = np.flatnonzero(stopped & np.r_[False, abs(speed[:-1]) > r["stopped_speed"]])
            ends = np.flatnonzero(stopped & np.r_[~stopped[1:], True])
            stop_offsets = [(-22, -24), (10, 18), (12, -24), (-18, 18)]
            stop_idx = 0
            for i in starts:
                matches = ends[ends >= i]
                if not len(matches):
                    continue
                j = matches[0]
                duration = r["times"][j]-r["times"][i]
                if duration < 1.5:
                    continue
                ox, oy = stop_offsets[stop_idx % len(stop_offsets)]
                stop_idx += 1
                ax.annotate(f"Stop {duration:.1f} s", r["track"][i, :2], xytext=(ox, oy),
                            textcoords="offset points", fontsize=8.2,
                            bbox=dict(fc="white", ec="#444444", lw=0.5, pad=1.5),
                            arrowprops=dict(arrowstyle="->", color="#000000", lw=0.8), zorder=9)
                trace.axvspan(r["times"][i], r["times"][j], ymin=.10, color=STATES["HOLD"],
                              alpha=.12, label="Measured rest")
        trace.set(xlabel="Elapsed time (s)", ylabel="Speed (m/s)", xlim=(0, r["m"]["duration_s"]))
        legend(trace)
    fig.legend(handles=[Patch(color=c, label=k) for k, c in STATES.items()],
               loc="upper center", ncol=6, frameon=False, fontsize=8)
    caption = "Hunter footprints; thinned pedestrian trajectory coloured by elapsed time; grey shading indicates source_unavailable"
    if detail:
        caption += "\n" + " | ".join(batch[0]["notes"]) + "  (Acceptance alone does not establish completion.)"
    save(fig, out, name, caption)


def render(runs, out, maps=None, padding=1.):
    def background(ax, batch, box=None):
        ids = {r["m"]["map"] for r in batch}
        map_id = ids.pop() if len(ids) == 1 else ""
        folder = maps/Path(map_id).name if maps and map_id else None
        draw_map_background(ax, bounds(batch, padding) if box is None else box, folder)
    background.padding = padding
    parking([r for r in runs if not r["m"]["episode"] and not r["m"]["exclusion_reason"]], out, background)
    episodes = sorted([r for r in runs if r["m"]["episode"]], key=lambda r: r["m"]["episode"])
    for codes, folder, fname in [
        (("E1", "E2"), out, "R7_pedestrian_E1_E2"),
        (("E3", "E4"), out, "R8_pedestrian_E3_E4"),
        (("E5", "E6"), out/"gallery", "R7_R8_pedestrian_jstyle_comparison_E5_E6"),
    ]:
        batch = [r for r in episodes if r["m"]["episode"] in codes]
        if batch:
            pedestrian(batch, folder, fname, background)
    for r in episodes:
        if r["m"]["episode"] == "E4":
            pedestrian([r], out, "R9_pedestrian_E4_replan_detail", background, True)
    fig, (ax, failures) = plt.subplots(1, 2, figsize=(12, 5))
    labels = []
    for controller, color in COLORS.items():
        for period in sorted({r["m"]["period_ms"] for r in runs if r["m"]["controller"] == controller}):
            batch = [r for r in runs if (r["m"]["controller"], r["m"]["period_ms"]) == (controller, period)]
            stats = timing([v for r in batch for v in r["compute"]], period)
            if stats["eligible_n"] == 0:
                continue
            i = len(labels)
            labels.append(f"{controller}\n({period:g} ms)\nn={stats['eligible_n']}/{sum(len(r['compute']) for r in batch)}")
            for key, marker in zip(("median", "p95", "max"), ("o", "^", "x")):
                ax.scatter(i, stats[f"compute_{key}_ms"], marker=marker, color=color, label=key)
            ax.hlines(period, i-.35, i+.35, color="black", ls="--", label="Period")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Controller pipeline (ms) • eligible / diagnostic cycles")
    legend(ax)
    failures.set_title("Difficult and interrupted cases")
    failures.axis("off")
    cases = [f"{m['attempt_id']}  {m['outcome']}   {m['duration_s']:.1f} s   final {m['final_cm']:.1f} cm"
             for m in (r["m"] for r in runs)
             if not m["episode"] and m["register_group"] in ("All_tests", "PP")
             and not any(tok in str(m["outcome"]).lower() for tok in ("completed", "complete", "success", "goal reached"))]
    failures.text(0, .98, "\n".join(cases[:22]) or "None registered", va="top", fontsize=7.5)
    save(fig, out, "R_compute_timing_and_failures")


def write_table(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pedestrian_events(meta, outages, replans):
    start, end = float(meta["t_start_s"]), float(meta["t_end_s"])
    spans, events, notes = [], [], []
    for p in outages:
        if p["uid"] == meta["uid"]:
            a = max(start, float(p["t_start_s"]))
            b = min(end, float(p["t_end_s"] or end))
            if b > a:
                spans.append((a-start, b-start))
    for p in replans:
        if p["uid"] != meta["uid"]:
            continue
        generation = "g"+p["generation"]
        included = False
        for field in ("request", "accepted", "rejected", "timeout", "path", "motion"):
            value = p.get(field+"_s")
            if value and start <= float(value) <= end:
                events.append((float(value)-start, generation+" "+field))
                included = True
        if included or (p["first_s"] and start <= float(p["first_s"]) <= end):
            desc = [generation, p["outcome"], p["path_execution"]]
            if p["max_deviation_m"]:
                desc.append(f"max deviation {float(p['max_deviation_m']):.2f} m")
            if p["off_path"].lower() in ("true", "1", "yes"):
                desc.append("off path")
            if p["stall_s"]:
                desc.append(f"stall {float(p['stall_s']):.1f} s")
            notes.append(" ".join(filter(None, desc)))
    return spans, sorted(events), notes


def add_episode(r, meta, archive, outages, replans):
    start, end = float(meta["t_start_s"]), float(meta["t_end_s"])
    r["outages"], r["events"], r["notes"] = pedestrian_events(meta, outages, replans)
    with np.load(archive, allow_pickle=False) as z:
        t = z["t_s"]
        use = (t >= start) & (t <= end)
        r["ped_t"] = t[use]-start
        r["ped_speed"] = z["speed"][use]
        r["ped_cmd"] = z["cmd_velocity_mps"][use]
        r["decision"] = [(stamp, dict(state=str(state), speed_limit_mps=limit,
                                       source_unavailable=not bool(fresh)))
                         for stamp, state, limit, fresh in zip(r["ped_t"], z["state"][use],
                                                               z["speed_limit_mps"][use], z["source_fresh"][use])]
    if not r["events"]:
        r["events"] = [(t, f"g{p['generation']} {p['state']}") for t, p in r["planner"]]


def main(argv=None):
    parser = argparse.ArgumentParser()
    base = Path("outputs/thesis/robot_results_v2")
    parser.add_argument("--telemetry-dir", type=Path, default=base/"telemetry")
    parser.add_argument("--register-dir", type=Path, default=base/"register")
    parser.add_argument("--maps-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/thesis/ch7_robot_20261224"))
    parser.add_argument("--padding", type=float, default=1.)
    args = parser.parse_args(argv)
    setup()
    reg, out = args.register_dir, args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    inputs = set()
    def table(name):
        path = reg/(name+".csv")
        inputs.add(path)
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    inventory = table("bag_inventory")
    bags = {p["uid"]: p for p in inventory}
    attempts, episodes = table("attempt_register"), table("pedestrian_episodes")
    outages, events = table("pedestrian_outages"), table("pedestrian_replans")
    cache_by_uid = {}

    def load_bag_cache(meta):
        uid = meta["uid"]
        if uid not in cache_by_uid:
            path = resolve_cache(args.telemetry_dir, meta)
            inputs.add(path)
            cache_by_uid[uid] = read_cache(path)
        return cache_by_uid[uid]

    runs = []
    for row in attempts:
        uid = row["uid"]
        meta = {**bags[uid], **row}
        if meta.get("group") == "pedestrian":
            continue
        cache = load_bag_cache(meta)
        r = analyse(meta, cache)
        if r is not None:
            runs.append(r)

    # Build one full-session pedestrian run per pedestrian bag (E1..E6) or synthetic episode row
    ped_uids_seen = set()
    for row in episodes:
        uid = row["uid"]
        ep_label = row.get("episode", "")
        if ep_label.startswith("E") and ep_label[1:].isdigit():
            meta = {**bags[uid], **row, "episode_id": ep_label}
            cache = load_bag_cache(meta)
            r = analyse(meta, cache)
            if r is not None:
                archive = reg/"pedestrian_npz"/(uid+".npz")
                inputs.add(archive)
                add_episode(r, meta, archive, outages, events)
                runs.append(r)
        elif uid not in ped_uids_seen:
            ped_uids_seen.add(uid)
            code = PED_MAP.get(uid, f"E{len(ped_uids_seen)}")
            bag_meta = bags[uid]
            meta = {**bag_meta, "episode_id": code, "episode": code, "attempt": "1",
                    "t_start_s": "0.0", "t_end_s": str(bag_meta["duration_s"])}
            cache = load_bag_cache(meta)
            r = analyse(meta, cache)
            if r is not None:
                archive = reg/"pedestrian_npz"/(re.sub(r"[^\w.-]", "_", uid)+".npz")
                inputs.add(archive)
                add_episode(r, meta, archive, outages, events)
                runs.append(r)

    metrics = [r["m"] for r in runs]
    write_table(out/"robot_attempt_tracking_metrics.csv", metrics)
    summary = []
    eligible = [m for m in metrics if not m["exclusion_reason"]]
    for g, c in dict.fromkeys((m["group"] or m["episode"], m["controller"]) for m in eligible):
        batch = [m for m in eligible if (m["group"] or m["episode"], m["controller"]) == (g, c)]
        result = dict(group=g, controller=c, attempts=len(batch),
                      completed=sum(any(tok in str(m["outcome"]).lower()
                                        for tok in ("success", "completed", "complete", "goal reached"))
                                    for m in batch))
        for key in ("lateral_rms_cm", "heading_rms_deg", "final_cm", "duration_s", "gamma_peak_deg"):
            values = [m[key] for m in batch if np.isfinite(m[key])]
            result["median_"+key] = float(np.median(values)) if values else NAN
        summary.append(result)
    write_table(out/"robot_group_summary.csv", summary)
    render(runs, out, args.maps_dir, args.padding)
    manifest = dict(inventory=len(inventory), registered=len(attempts), episodes=len(episodes),
                    processed=len(metrics), excluded=len(metrics)-len(eligible),
                    unmatched_pp=[m["attempt_id"] for m in metrics if m["register_group"] == "PP"
                                  and not (m["side"] and m["leg"])],
                    unique_bags=len(set(m["uid"] for m in metrics)),
                    eligible=sum(m["eligible_n"] for m in metrics),
                    inputs={str(p): digest(p) for p in sorted(inputs)},
                    outputs={str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*"))
                             if p.suffix in (".pdf", ".png", ".csv")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf8")


if __name__ == "__main__":
    main()

