"""Editable timetable for scenarios: base weekday tables + edits + RAPTOR build.

Base tables (cached in work/tt/): stop_times for the model weekday with smoothed stop-to-stop running
time `tseg` (checkpoint stretches shared by distance, as in phase 1), the free-running time `tfree`
of each bus segment, and a nearest-road-edge match for bus segments (for congestion feedback).
Edits: bus lanes, congestion response, frequency fill, short-turn regional rail, new routes/stops,
commuter-rail zone changes. build() returns the same dict as raptor.load() plus RT, S tables.
"""
import os, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer

G = "raw/t/gtfs/"; C = "work/tt/"
TF = Transformer.from_crs(4326, 26986, always_xy=True)


def base_tables():
    if os.path.exists(C + "st.parquet"):
        return (pd.read_parquet(C + "st.parquet"), pd.read_parquet(C + "trips.parquet"), pd.read_parquet(C + "stops.parquet"),
                pd.read_parquet(C + "routes.parquet"))
    os.makedirs(C, exist_ok=True)
    tid = pd.read_parquet("work/trip_ids.parquet").trip_id
    trips = pd.read_csv(G + "trips.txt", dtype=str); trips = trips[trips.trip_id.isin(tid)]
    routes = pd.read_csv(G + "routes.txt", dtype=str)
    st = pd.read_csv(G + "stop_times.txt", dtype={"trip_id": str, "stop_id": str, "checkpoint_id": str},
                     usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "timepoint", "checkpoint_id"])
    st = st[st.trip_id.isin(tid)]
    hms = lambda s: (lambda p: p[0].astype(int) * 3600 + p[1].astype(int) * 60 + p[2].astype(int))(s.str.split(":", expand=True))
    st["arr"] = hms(st.arrival_time); st["dep"] = hms(st.departure_time)
    st = st.drop(columns=["arrival_time", "departure_time"]).sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
    stops = pd.read_csv(G + "stops.txt", dtype=str)
    stops = stops[stops.stop_id.isin(st.stop_id.unique())].reset_index(drop=True)
    stops["x"], stops["y"] = TF.transform(stops.stop_lon.astype(float).values, stops.stop_lat.astype(float).values)
    st = st.merge(trips[["trip_id", "route_id", "direction_id"]], on="trip_id", how="left")
    st["rtype"] = st.route_id.map(routes.set_index("route_id").route_type).astype(int)
    # smoothed segment times (to the next stop) between checkpoints, shared by distance
    xy = stops.set_index("stop_id")[["x", "y"]]
    st["nxt"] = st.groupby("trip_id").stop_id.shift(-1)
    d = np.hypot(xy.x.reindex(st.stop_id).values - xy.x.reindex(st.nxt).values, xy.y.reindex(st.stop_id).values - xy.y.reindex(st.nxt).values) * 1.15
    st["d"] = np.nan_to_num(d)
    tp = st.checkpoint_id.notna() | (st.timepoint == 1) | (st.groupby("trip_id").cumcount() == 0)
    st["stretch"] = tp.groupby(st.trip_id).cumsum()
    g = st.groupby(["trip_id", "stretch"])
    sd = g.d.transform("sum"); s0 = g.dep.transform("first")
    nxt_tp = st[tp][["trip_id", "stretch", "dep"]].copy(); nxt_tp["stretch"] -= 1
    st = st.merge(nxt_tp.rename(columns={"dep": "s_end"}), on=["trip_id", "stretch"], how="left")
    st["s_d"] = sd.values; st["s0"] = s0.values
    last = st.nxt.isna()
    st["tseg"] = np.where(last, 0.0, ((st.s_end - st.s0) * st.d / st.s_d.replace(0, np.nan)))
    # fallback where a stretch has no end checkpoint: the raw schedule difference
    raw = st.groupby("trip_id").arr.shift(-1) - st.dep
    st["tseg"] = st.tseg.fillna(raw).fillna(0).clip(lower=0)
    st["dwell"] = (st.dep - st.arr).clip(lower=0)
    bus = st.rtype == 3
    fr = st[bus & ~last].groupby(["stop_id", "nxt"]).tseg.quantile(0.1).rename("tfree")
    st = st.join(fr, on=["stop_id", "nxt"])
    st["tfree"] = np.minimum(st.tfree.fillna(st.tseg), st.tseg)
    st["hour"] = (st.dep // 3600).astype(int)
    # nearest road edge (both directions) for each bus segment, for congestion feedback
    E = pd.read_parquet("work/road_edges.parquet"); N = pd.read_parquet("work/road_nodes.parquet")
    mx = (N.x.values[E.u] + N.x.values[E.v]) / 2; my = (N.y.values[E.u] + N.y.values[E.v]) / 2
    ok = ~E.cls.isin(["motorway"]).values & ~E.link.values
    tree = cKDTree(np.c_[mx[ok], my[ok]])
    sx = (xy.x.reindex(st.stop_id).values + xy.x.reindex(st.nxt).values) / 2
    sy = (xy.y.reindex(st.stop_id).values + xy.y.reindex(st.nxt).values) / 2
    m = bus.values & ~last.values
    dist, idx = tree.query(np.c_[sx[m], sy[m]])
    st["edge"] = -1
    st.loc[m, "edge"] = np.where(dist < 60, E.eid.values[ok][idx], -1)
    st = st.drop(columns=["s_end", "s_d", "s0", "stretch", "timepoint"])
    st.to_parquet(C + "st.parquet"); trips.to_parquet(C + "trips.parquet"); stops.to_parquet(C + "stops.parquet"); routes.to_parquet(C + "routes.parquet")
    return st, trips, stops, routes


def retime(st, mask_trips=None):
    """Recompute arr/dep from the first departure + cumulative (tseg + dwell)."""
    st = st.sort_values(["trip_id", "stop_sequence"])
    first = st.groupby("trip_id").dep.transform("first")
    step = (st.tseg + 0).groupby(st.trip_id).cumsum() - st.tseg
    dw = st.dwell.groupby(st.trip_id).cumsum() - st.dwell
    arr = first + step + dw
    st["arr"] = np.round(arr).astype(np.int64); st["dep"] = (st.arr + st.dwell).astype(np.int64)
    st.loc[st.groupby("trip_id").cumcount() == 0, "arr"] = st.dep
    return st


# ---------------- edits ----------------
def bus_lanes(st, stops, streets, keep=0.2):
    """Bus lanes on (street, town) pairs: segments whose both ends are on these streets keep only
    `keep` of their delay above free running (bus lanes + signal priority + level boarding remove most)."""
    on = stops.set_index("stop_id")[["on_street", "municipality"]]
    k1 = list(zip(on.on_street.reindex(st.stop_id).values, on.municipality.reindex(st.stop_id).values))
    k2 = list(zip(on.on_street.reindex(st.nxt).values, on.municipality.reindex(st.nxt).values))
    S = set(map(tuple, streets))
    m = np.array([a in S and b in S for a, b in zip(k1, k2)]) & (st.rtype.values == 3)
    st.loc[m, "tseg"] = st.tfree[m] + keep * (st.tseg[m] - st.tfree[m]).clip(lower=0)
    st["lane"] = (st["lane"].fillna(False).astype(bool).values if "lane" in st else False) | m
    return st, m


def congestion_response(st, ratio_by_edge_hour):
    """Mixed-traffic bus segments: delay above free running scales with the change of road delay on the
    matched edge at that hour (scenario delay / base delay), clipped to [0.3, 1.6]."""
    st = st.reset_index(drop=True)
    lane = st["lane"].fillna(False).astype(bool).values if "lane" in st else np.zeros(len(st), bool)
    m = (st.edge.values >= 0) & ~lane
    h = np.clip(st.hour.values[m], 5, 23)
    r = ratio_by_edge_hour[np.clip(h - 5, 0, 18), st.edge.values[m]]
    base_tseg = st.tseg0.values[m] if "tseg0" in st else st.tseg.values[m]
    tseg = st.tseg.values.copy()
    tseg[m] = st.tfree.values[m] + np.clip(r, 0.3, 1.6) * np.clip(base_tseg - st.tfree.values[m], 0, None)
    st["tseg"] = tseg
    return st


def fill_frequency(st, trips, route_ids, headway, h0=6, h1=21, truncate_to=None):
    """Add copies of existing trips so no gap between departures (per route, direction, first stop)
    exceeds `headway` seconds between h0 and h1. truncate_to: set of stop_ids; copies keep only the
    stretch of the trip inside it (short-turn service). Returns st, trips, added vehicle-hours."""
    sel = st[st.route_id.isin(route_ids)]
    first = sel.groupby("trip_id").agg(dep=("dep", "first"), rid=("route_id", "first"), dirn=("direction_id", "first"),
                                       s0=("stop_id", "first"), n=("stop_id", "size"))
    # most common pattern per route/direction serves as template
    new_rows, new_trips, vh = [], [], 0.0
    for (rid, dirn), d in first.groupby(["rid", "dirn"]):
        main = d.n.idxmax() if False else d.groupby("s0").size().idxmax()
        d = d[d.s0 == main].sort_values("dep")
        deps = d.dep.values
        if len(deps) == 0:
            continue
        tpl_ids = d.index.values
        grid = list(deps)
        for t in range(h0 * 3600, h1 * 3600, 60):
            pass
        cur = list(deps)
        add = []
        bounds = [h0 * 3600] + [x for x in cur if h0 * 3600 <= x <= h1 * 3600] + [h1 * 3600]
        allp = sorted(set(cur))
        # fill gaps inside [h0, h1]
        pts = sorted([x for x in allp if h0 * 3600 - headway <= x <= h1 * 3600 + headway])
        if not pts:
            pts = [h0 * 3600]
            add.append(h0 * 3600)
        if pts[0] > h0 * 3600:
            k = int(np.ceil((pts[0] - h0 * 3600) / headway)); add += [pts[0] - i * headway for i in range(1, k + 1)]
        for a, b in zip(pts[:-1], pts[1:]):
            gap = b - a
            if gap > headway:
                k = int(np.ceil(gap / headway)) - 1
                add += [a + gap * (i + 1) / (k + 1) for i in range(k)]
        if pts[-1] < h1 * 3600:
            k = int(np.ceil((h1 * 3600 - pts[-1]) / headway)); add += [pts[-1] + i * headway for i in range(1, k + 1)]
        tpl = st[st.trip_id.isin(tpl_ids)]
        tdep = first.loc[tpl_ids].dep
        for j, t in enumerate(add):
            src = tdep.index[np.argmin(np.abs(tdep.values - t))]
            rows = tpl[tpl.trip_id == src].copy()
            if truncate_to is not None:
                rows = rows[rows.stop_id.isin(truncate_to)]
                if len(rows) < 2:
                    continue
            shift = t - rows.dep.iloc[0]
            nid = f"X{rid}_{dirn}_{j}_{int(t)}"
            rows["trip_id"] = nid; rows["arr"] += shift; rows["dep"] += shift; rows["hour"] = (rows.dep // 3600).astype(int)
            new_rows.append(rows)
            tr = trips[trips.trip_id == src].copy(); tr["trip_id"] = nid; new_trips.append(tr)
            vh += (rows.arr.iloc[-1] - rows.dep.iloc[0]) / 3600
    if new_rows:
        st = pd.concat([st] + new_rows, ignore_index=True); trips = pd.concat([trips] + new_trips, ignore_index=True)
    return st, trips, vh


def new_route(st, trips, stops, routes, rid, name, rtype, stop_ll, speed_kmh, dwell, headways, fare_class="Local Bus", parent=None):
    """New line through (lat, lon) points; headways: list of (h_from, h_to, seconds). Runs both directions.
    New stops get parent stations from `parent` (list) so transfers to existing stations work."""
    new_stops = []
    for i, (la, lo) in enumerate(stop_ll):
        x, y = TF.transform(lo, la)
        new_stops.append({"stop_id": f"{rid}-{i}", "stop_name": f"{name} {i}", "stop_lat": str(la), "stop_lon": str(lo), "x": x, "y": y,
                          "parent_station": (parent[i] if parent else None), "vehicle_type": str(rtype), "municipality": "",
                          "zone_id": "", "on_street": "", "location_type": "0"})
    ns = pd.DataFrame(new_stops)
    stops = pd.concat([stops, ns], ignore_index=True)
    routes = pd.concat([routes, pd.DataFrame([{"route_id": rid, "route_short_name": name, "route_long_name": name, "route_type": str(rtype),
                                               "route_fare_class": fare_class, "line_id": f"line-{rid}", "network_id": "new"}])], ignore_index=True)
    rows, tr, vh = [], [], 0.0
    for dirn, seq in ((0, ns), (1, ns.iloc[::-1])):
        d = np.r_[0, np.hypot(np.diff(seq.x.values), np.diff(seq.y.values)) * 1.25]
        run = d / (speed_kmh / 3.6)
        for (a, b, hw) in headways:
            for t in np.arange(a * 3600, b * 3600, hw):
                tid = f"{rid}_{dirn}_{int(t)}"
                arr = t + np.cumsum(run) + dwell * np.arange(len(seq))
                rows.append(pd.DataFrame({"trip_id": tid, "stop_id": seq.stop_id.values, "stop_sequence": np.arange(len(seq)), "arr": arr.astype(int),
                                          "dep": (arr + dwell).astype(int), "route_id": rid, "direction_id": str(dirn), "rtype": rtype,
                                          "tseg": np.r_[run[1:], 0], "tfree": np.r_[run[1:], 0], "dwell": dwell, "edge": -1,
                                          "hour": (arr // 3600).astype(int)}))
                tr.append({"trip_id": tid, "route_id": rid, "service_id": "new", "direction_id": str(dirn)})
                vh += (arr[-1] - t + dwell) / 3600
    st = pd.concat([st] + rows, ignore_index=True); trips = pd.concat([trips, pd.DataFrame(tr)], ignore_index=True)
    return st, trips, stops, routes, vh


def extend_line(st, trips, stops, route_id, at_stop_parent, new_ll, new_parent, run_s, name):
    """Extend every trip of a line that ends/starts at a terminal (e.g. Blue Line Bowdoin -> Charles/MGH)."""
    x, y = TF.transform(new_ll[1], new_ll[0])
    sid = f"{route_id}-ext"
    stops = pd.concat([stops, pd.DataFrame([{"stop_id": sid, "stop_name": name, "stop_lat": str(new_ll[0]), "stop_lon": str(new_ll[1]), "x": x, "y": y,
                                             "parent_station": new_parent, "vehicle_type": "1", "municipality": "Boston", "zone_id": "", "on_street": ""}])], ignore_index=True)
    par = stops.set_index("stop_id").parent_station
    s = st[st.route_id == route_id]
    g = s.groupby("trip_id")
    last = g.tail(1); firstr = g.head(1)
    add = []
    for _, r in last[last.stop_id.map(par) == at_stop_parent].iterrows():
        n = r.copy(); n["stop_id"] = sid; n["stop_sequence"] = r.stop_sequence + 1; n["arr"] = r.dep + run_s; n["dep"] = n.arr; n["tseg"] = 0
        add.append(n)
    for _, r in firstr[firstr.stop_id.map(par) == at_stop_parent].iterrows():
        n = r.copy(); n["stop_id"] = sid; n["stop_sequence"] = r.stop_sequence - 1; n["dep"] = r.arr - run_s; n["arr"] = n.dep; n["tseg"] = run_s
        add.append(n)
    st = pd.concat([st, pd.DataFrame(add)], ignore_index=True)
    vh = len(add) * run_s / 3600
    return st, stops, vh


# ---------------- build ----------------
def build(st, trips, stops, routes, crz_override=None, free_routes=()):
    st = st.sort_values(["trip_id", "stop_sequence"])
    stops = stops[stops.stop_id.isin(st.stop_id.unique())].reset_index(drop=True)
    stops["sidx"] = np.arange(len(stops))
    s_idx = stops.set_index("stop_id").sidx
    st = st.assign(s=st.stop_id.map(s_idx).values)
    # enforce non-decreasing times within trips
    st["arr"] = st.groupby("trip_id").arr.cummax(); st["dep"] = np.maximum(st.dep, st.arr); st["dep"] = st.groupby("trip_id").dep.cummax()
    seqs = st.groupby("trip_id", sort=False).s.agg(tuple)
    rid = st.groupby("trip_id", sort=False).route_id.first()
    fdep = st.groupby("trip_id", sort=False).dep.first()
    key = pd.DataFrame({"rid": rid, "seq": seqs, "dep": fdep}).sort_values("dep")
    arrs = {t: g.arr.values for t, g in st.groupby("trip_id", sort=False)}
    deps_ = {t: g.dep.values for t, g in st.groupby("trip_id", sort=False)}
    R_stops, R_off, T_arr, T_dep, R_trip_off, R_gtfs, trip_ids = [], [0], [], [], [0], [], []
    for (r, s), d in key.groupby(["rid", "seq"], sort=False):
        groups = [[]]
        for tid in d.index:
            if groups[-1] and np.any(arrs[tid] < arrs[groups[-1][-1]]):
                groups.append([])
            groups[-1].append(tid)
        for gr in groups:
            R_stops.extend(s); R_off.append(len(R_stops)); R_gtfs.append(r)
            for tid in gr:
                T_arr.extend(arrs[tid]); T_dep.extend(deps_[tid]); trip_ids.append(tid)
            R_trip_off.append(len(trip_ids))
    nR = len(R_gtfs); nS = len(stops)
    sr = [[] for _ in range(nS)]
    for r in range(nR):
        for i, s in enumerate(R_stops[R_off[r]:R_off[r + 1]]):
            sr[s].append((r, i))
    SR_off = np.cumsum([0] + [len(v) for v in sr]); SR = np.array([v for l in sr for v in l], dtype=np.int32).reshape(-1, 2)
    xy = stops[["x", "y"]].values; tree = cKDTree(xy)
    pairs = tree.query_pairs(400, output_type="ndarray")
    dd = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T) * 1.3
    fp = np.vstack([np.c_[pairs, dd], np.c_[pairs[:, ::-1], dd]])
    par = stops.parent_station.fillna(stops.stop_id).values
    same = par[fp[:, 0].astype(int)] == par[fp[:, 1].astype(int)]
    secs = np.where(same, np.maximum(fp[:, 2] / 1.2, 60) + 60, fp[:, 2] / 1.2 + 30).astype(np.int32)
    o = np.lexsort((secs, fp[:, 0])); fp = fp[o]; secs = secs[o]
    FP_off = np.searchsorted(fp[:, 0], np.arange(nS + 1)).astype(np.int32)
    rt = routes.drop_duplicates("route_id").set_index("route_id")
    RT = pd.DataFrame({"gtfs_route": R_gtfs, "nstops": np.diff(R_off), "ntrips": np.diff(R_trip_off)})
    RT["type"] = RT.gtfs_route.map(rt.route_type).astype(int)
    RT["name"] = RT.gtfs_route.map(rt.route_short_name.fillna(rt.route_long_name))
    RT["fare_class"] = RT.gtfs_route.map(rt.route_fare_class)
    net = RT.gtfs_route.map(rt.network_id).fillna("").values
    fc = RT.fare_class.fillna("").values
    free = net == "local_bus_free"
    free |= RT.gtfs_route.isin([str(x) for x in free_routes]).values
    z = dict(R_stops=np.array(R_stops, np.int32), R_off=np.array(R_off, np.int32), R_trip_off=np.array(R_trip_off, np.int32),
             T_arr=np.array(T_arr, np.int32), T_dep=np.array(T_dep, np.int32), SR_off=SR_off.astype(np.int32), SR=SR,
             FP_off=FP_off, FP_to=fp[:, 1].astype(np.int32), FP_t=secs, R_type=RT.type.values.astype(np.int8))
    n = np.diff(z["R_off"]); nt = np.diff(z["R_trip_off"])
    z["R_data_off"] = np.concatenate([[0], np.cumsum(n * nt)]).astype(np.int64)
    z["nS"] = nS
    z["R_fare"] = np.select([free, fc == "Commuter Rail", RT.type.values == 4, fc == "Inner Express", fc == "Outer Express", fc == "Rapid Transit"],
                            [6, 2, 3, 4, 5, 1], 0).astype(np.int8)
    t = RT.type.values
    z["R_bit"] = np.select([t == 3, (t == 0) | (t == 1), t == 2, t == 4], [1, 2, 4, 8], 1).astype(np.int8)
    zid = stops.zone_id.fillna("").str.extract(r"CR-zone-(\w+)")[0].fillna("")
    crz = np.array([0 if v == "1A" else (int(v) if v.isdigit() else -1) for v in zid], np.int8)
    if crz_override is not None:
        m = stops.stop_id.isin(crz_override).values & (crz > 0)
        crz[m] = 0
    z["S_crz"] = crz
    z["trip_ids"] = np.array(trip_ids)
    return z, RT, stops


def vehicle_hours(st):
    g = st.groupby("trip_id").agg(a=("dep", "first"), b=("arr", "last"), rt=("rtype", "first"), rid=("route_id", "first"))
    g["h"] = (g.b - g.a) / 3600
    return g
