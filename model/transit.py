"""Build RAPTOR timetable arrays from the MBTA GTFS for one representative weekday.

Output work/raptor.npz plus work/stops.parquet, work/routes.parquet (route = trips sharing a stop sequence).
"""
import numpy as np, pandas as pd, sys
from scipy.spatial import cKDTree
from pyproj import Transformer

DATE = int(sys.argv[1]) if len(sys.argv) > 1 else 20270113   # Wednesday, schools and colleges in session
G = "raw/t/gtfs/"
cal = pd.read_csv(G + "calendar.txt", dtype={"service_id": str})
cd = pd.read_csv(G + "calendar_dates.txt", dtype={"service_id": str})
dow = pd.Timestamp(str(DATE)).day_name().lower()
on = set(cal[(cal.start_date <= DATE) & (cal.end_date >= DATE) & (cal[dow] == 1)].service_id)
on |= set(cd[(cd.date == DATE) & (cd.exception_type == 1)].service_id)
on -= set(cd[(cd.date == DATE) & (cd.exception_type == 2)].service_id)
routes = pd.read_csv(G + "routes.txt", dtype=str)
trips = pd.read_csv(G + "trips.txt", dtype=str)
trips = trips[trips.service_id.isin(on)]
st = pd.read_csv(G + "stop_times.txt", dtype={"trip_id": str, "stop_id": str},
                 usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"])
st = st[st.trip_id.isin(trips.trip_id)]
hms = lambda s: (lambda p: p[0].astype(int) * 3600 + p[1].astype(int) * 60 + p[2].astype(int))(s.str.split(":", expand=True))
st["arr"] = hms(st.arrival_time); st["dep"] = hms(st.departure_time)
st = st.sort_values(["trip_id", "stop_sequence"])
stops = pd.read_csv(G + "stops.txt", dtype=str)
stops = stops[stops.stop_id.isin(st.stop_id.unique())].reset_index(drop=True)
stops["sidx"] = np.arange(len(stops))
tf = Transformer.from_crs(4326, 26986, always_xy=True)
stops["x"], stops["y"] = tf.transform(stops.stop_lon.astype(float).values, stops.stop_lat.astype(float).values)
st["s"] = st.stop_id.map(stops.set_index("stop_id").sidx)

# group trips into RAPTOR routes by stop sequence (and GTFS route, for reporting)
seq = st.groupby("trip_id").s.apply(tuple)
t = trips.set_index("trip_id").loc[seq.index]
key = pd.Series(list(zip(t.route_id, seq.values)), index=seq.index)
first_dep = st.groupby("trip_id").dep.first()
R_stops, R_off, T_arr, T_dep, T_off, R_trip_off, R_gtfs, R_n, trip_ids = [], [0], [], [], [0], [0], [], [], []
by = {}
for tid, k in key.items():
    by.setdefault(k, []).append(tid)
stg = {tid: g for tid, g in st.groupby("trip_id")}
for (rid, s), tids in by.items():
    tids.sort(key=lambda x: first_dep[x])
    # split if overtaking (FIFO violated) — rare; put offending trips into their own route
    groups = [[]]
    for tid in tids:
        a = stg[tid].arr.values
        if groups[-1] and np.any(a < stg[groups[-1][-1]].arr.values):
            groups.append([])
        groups[-1].append(tid)
    for g in groups:
        R_stops.extend(s); R_off.append(len(R_stops)); R_gtfs.append(rid); R_n.append(len(s))
        for tid in g:
            x = stg[tid]; T_arr.extend(x.arr.values); T_dep.extend(x.dep.values); trip_ids.append(tid)
        R_trip_off.append(len(trip_ids))
nR = len(R_gtfs)
# stop -> routes (with position of the stop in that route)
sr = [[] for _ in range(len(stops))]
for r in range(nR):
    for i, s in enumerate(R_stops[R_off[r]:R_off[r + 1]]):
        sr[s].append((r, i))
SR_off = np.cumsum([0] + [len(v) for v in sr]); SR = np.array([v for l in sr for v in l], dtype=np.int32).reshape(-1, 2)

# footpaths between stops within 400 m (walk at 1.2 m/s on 1.3x straight-line), and same-station platforms
xy = stops[["x", "y"]].values; tree = cKDTree(xy)
pairs = tree.query_pairs(400, output_type="ndarray")
d = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T) * 1.3
fp = np.vstack([np.c_[pairs, d], np.c_[pairs[:, ::-1], d]])
par = stops.parent_station.fillna(stops.stop_id).values
same = par[fp[:, 0].astype(int)] == par[fp[:, 1].astype(int)]
secs = np.where(same, np.maximum(fp[:, 2] / 1.2, 60) + 60, fp[:, 2] / 1.2 + 30).astype(np.int32)
o = np.lexsort((secs, fp[:, 0])); fp = fp[o]; secs = secs[o]
FP_off = np.searchsorted(fp[:, 0], np.arange(len(stops) + 1)).astype(np.int32)

rt = routes.set_index("route_id")
RT = pd.DataFrame({"gtfs_route": R_gtfs, "nstops": R_n, "ntrips": np.diff(R_trip_off)})
RT["type"] = RT.gtfs_route.map(rt.route_type).astype(int)          # 0 LR 1 subway 2 rail 3 bus 4 ferry
RT["name"] = RT.gtfs_route.map(rt.route_short_name.fillna(rt.route_long_name))
RT["fare_class"] = RT.gtfs_route.map(rt.route_fare_class)
RT["line"] = RT.gtfs_route.map(rt.line_id)
np.savez_compressed("work/raptor.npz",
    R_stops=np.array(R_stops, np.int32), R_off=np.array(R_off, np.int32), R_trip_off=np.array(R_trip_off, np.int32),
    T_arr=np.array(T_arr, np.int32), T_dep=np.array(T_dep, np.int32), SR_off=SR_off.astype(np.int32), SR=SR,
    FP_off=FP_off, FP_to=fp[:, 1].astype(np.int32), FP_t=secs, R_type=RT.type.values.astype(np.int8))
RT.to_parquet("work/routes.parquet")
stops[["sidx", "stop_id", "stop_name", "parent_station", "x", "y", "stop_lat", "stop_lon", "zone_id", "municipality", "vehicle_type"]].to_parquet("work/stops.parquet")
pd.Series(trip_ids, name="trip_id").to_frame().to_parquet("work/trip_ids.parquet")
print(f"date {DATE}: {len(trip_ids)} trips, {nR} RAPTOR routes, {len(stops)} stops, {len(fp)} footpaths")
print(RT.groupby("type").ntrips.sum().to_dict())
