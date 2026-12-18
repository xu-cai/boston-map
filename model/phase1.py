"""Phase 1 — today's picture from observed data, before any modelling.

1. Bus bottlenecks: stop-to-stop scheduled running times (current GTFS) by hour, against the fastest
   time on the same segment, weighted by Fall 2025 passenger loads -> passenger-hours of delay per day.
2. Rail crowding: Fall 2025 hourly on-board flow by station leaving each station, against capacity
   (trains that hour in GTFS x cars x MBTA policy load per car, Service Delivery Policy 2017 App. B).
3. Jobs: LODES 2022 workplace jobs per zone (for access maps).
"""
import numpy as np, pandas as pd, json
from scipy.spatial import cKDTree

OUT = "work/p1/"
import os; os.makedirs(OUT, exist_ok=True)
S = pd.read_parquet("work/stops.parquet").set_index("stop_id")
G = "raw/t/gtfs/"
trips = pd.read_csv(G + "trips.txt", dtype=str)
routes = pd.read_csv(G + "routes.txt", dtype=str).set_index("route_id")
tid = pd.read_parquet("work/trip_ids.parquet").trip_id
st = pd.read_csv(G + "stop_times.txt", dtype={"trip_id": str, "stop_id": str}, usecols=["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "timepoint", "checkpoint_id"])
st = st[st.trip_id.isin(tid)].sort_values(["trip_id", "stop_sequence"])
hms = lambda s: (lambda p: p[0].astype(int) * 3600 + p[1].astype(int) * 60 + p[2].astype(int))(s.str.split(":", expand=True))
st["arr"] = hms(st.arrival_time); st["dep"] = hms(st.departure_time)
st = st.merge(trips[["trip_id", "route_id", "direction_id"]], on="trip_id")
st["rtype"] = st.route_id.map(routes.route_type).astype(int)

# ---------- 1. bus segments ----------
# MBTA times are whole minutes, so stop-to-stop hops are often 0 min. Work between timepoints instead:
# each stop gets the running time of its timepoint-to-timepoint stretch, shared by distance.
b = st[st.rtype == 3].copy()
xy = S[["x", "y"]]
b["nxt"] = b.groupby("trip_id").stop_id.shift(-1)
b["d"] = np.hypot(xy.x.reindex(b.stop_id).values - xy.x.reindex(b.nxt).values, xy.y.reindex(b.stop_id).values - xy.y.reindex(b.nxt).values) * 1.15
b["d"] = b.d.fillna(0)
b["tp"] = b.checkpoint_id.notna() | (b.timepoint == 1) | (b.groupby("trip_id").cumcount() == 0)
b["stretch"] = b.groupby("trip_id").tp.cumsum()
gs = b.groupby(["trip_id", "stretch"])
b["s_d"] = gs.d.transform("sum")
b["s_t"] = gs.dep.transform("first")
# stretch running time = departure at next timepoint - departure at this timepoint
tpd = b[b.tp][["trip_id", "stretch", "dep"]].copy(); tpd["stretch"] -= 1
b = b.merge(tpd.rename(columns={"dep": "s_end"}), on=["trip_id", "stretch"], how="left")
b = b.dropna(subset=["nxt", "s_end"])
b["t"] = ((b.s_end - b.s_t) * b.d / b.s_d.replace(0, np.nan)).fillna(0)
b["dist"] = b.d
b["hour"] = (b.dep // 3600) % 24
seg = b.groupby(["stop_id", "nxt"]).agg(tfree=("t", lambda s: max(np.percentile(s, 10), 5)), dist=("dist", "first"), ntrips=("t", "size"))
segh = b.groupby(["stop_id", "nxt", "hour"]).agg(t=("t", "mean"), n=("t", "size"))
R = pd.read_csv("raw/t/mbta/MBTA_Bus_Ridership_by_Trip_Season_Route_Line_and_Stop_Fall_2025.csv", dtype={"GTFS route_id": str, "GTFS stop_id": str})
R.columns = ["route", "dir", "start", "stop_name", "stop_id", "seq", "year", "day", "on", "off", "load", "variant", "samples"]
def _sec(v):
    v = str(v)
    if ":" in v:
        p = v.split(":"); return int(p[0]) * 3600 + int(p[1]) * 60
    return int(round(float(v) * 86400))
R["start_s"] = R.start.map(_sec)
R = R[R.day == "Wkdy"].sort_values(["route", "dir", "start", "variant", "seq"])
g = R.groupby(["route", "dir", "start", "variant"])
R["nxt"] = g.stop_id.shift(-1)
R = R.dropna(subset=["nxt"])
# segment start hour ~ trip start hour + elapsed; approximate with trip start hour plus scheduled cumulative time
R = R.join(seg, on=["stop_id", "nxt"], how="inner")
R["cum"] = R.groupby(["route", "dir", "start", "variant"]).tfree.cumsum()
R["hour"] = ((R.start_s + R.cum * 1.2) // 3600).astype(int) % 24
R = R.join(segh.t.rename("tsched"), on=["stop_id", "nxt", "hour"])
R["tsched"] = R.tsched.fillna(R.tfree)
R["delay_ph"] = R.load * (R.tsched - R.tfree) / 3600          # passenger-hours of delay vs free running
R["pax_h"] = R.load * R.tsched / 3600
segs = R.groupby(["stop_id", "nxt"]).agg(riders=("load", "sum"), delay_ph=("delay_ph", "sum"), pax_h=("pax_h", "sum"),
                                       tfree=("tfree", "first"), dist=("dist", "first"), routes=("route", lambda s: ",".join(sorted(set(s)))),
                                       peak_load=("load", "max"))
am = R[R.hour.isin([7, 8])].groupby(["stop_id", "nxt"]).tsched.mean(); segs["t_am"] = am
pm = R[R.hour.isin([16, 17])].groupby(["stop_id", "nxt"]).tsched.mean(); segs["t_pm"] = pm
segs = segs.reset_index()
segs["v_free"] = segs.dist / segs.tfree * 3.6
segs["v_pm"] = segs.dist / segs.t_pm * 3.6
segs["street"] = S.on_street.reindex(segs.stop_id).values if "on_street" in S else ""
stops_raw = pd.read_csv(G + "stops.txt", dtype=str).set_index("stop_id")
segs["street"] = stops_raw.on_street.reindex(segs.stop_id).values
segs["town"] = stops_raw.municipality.reindex(segs.stop_id).values
segs["lon1"] = S.stop_lon.astype(float).reindex(segs.stop_id).values; segs["lat1"] = S.stop_lat.astype(float).reindex(segs.stop_id).values
segs["lon2"] = S.stop_lon.astype(float).reindex(segs.nxt).values; segs["lat2"] = S.stop_lat.astype(float).reindex(segs.nxt).values
segs.to_parquet(OUT + "bus_segments.parquet")
cor = segs.dropna(subset=["street"]).groupby(["street", "town"]).agg(delay_ph=("delay_ph", "sum"), riders=("riders", "max"),
        km=("dist", lambda s: s.sum() / 2000), routes=("routes", lambda s: ",".join(sorted(set(",".join(s).split(","))))[:60]),
        v_pm=("v_pm", "median")).sort_values("delay_ph", ascending=False)
cor.to_csv(OUT + "bus_corridors.csv")
print("BUS: total weekday passenger-hours of delay vs free-running:", round(segs.delay_ph.sum()), "of", round(segs.pax_h.sum()), "pax-h on board")
print(cor.head(15).round(1).to_string())

# ---------- 2. rail crowding ----------
RH = pd.read_csv("raw/t/mbta/rail_hour_2025.csv")
RH = RH[RH.day_type_name == "Weekday"].copy()
RH["hour"] = RH.hour_of_service.str[:2].astype(int)
CAR = {"Red": 163 * 6, "Orange": 141 * 6, "Blue": 86 * 6, "Mattapan": 73}   # policy peak load per train
r = st[st.rtype.isin([0, 1])].copy()
r["parent"] = S.parent_station.reindex(r.stop_id).values
r["line"] = r.route_id.str.split("-").str[0]
r["hour"] = (r.dep // 3600) % 24
dirn = pd.read_csv(G + "directions.txt", dtype=str)
dmap = {("Red", "0"): "SB", ("Red", "1"): "NB", ("Orange", "0"): "SB", ("Orange", "1"): "NB", ("Blue", "0"): "WB", ("Blue", "1"): "EB",
        ("Green", "0"): "WB", ("Green", "1"): "EB", ("Mattapan", "0"): "SB", ("Mattapan", "1"): "NB"}
r["dir"] = [dmap.get((l, d), "") for l, d in zip(r.line, r.direction_id)]
tph = r.groupby(["line", "parent", "dir", "hour"]).trip_id.nunique().rename("trains").reset_index()
RH["line"] = RH.route_id.str.split("-").str[0]
RH = RH.merge(tph, left_on=["line", "parent_station", "dir_id", "hour"], right_on=["line", "parent", "dir", "hour"], how="left")
RH["cap"] = RH.trains * RH.line.map(CAR).fillna(200)    # Green Line: 2-car trains x 100
RH["vc"] = RH.average_flow / RH.cap
RH.to_parquet(OUT + "rail_hour.parquet")
pk = RH[RH.hour.isin([7, 8, 16, 17])].sort_values("vc", ascending=False)
print("\nRAIL: most crowded station departures (flow / policy capacity), weekday peak hours")
print(pk[["line", "stop_name", "dir_id", "hour", "average_flow", "trains", "cap", "vc"]].head(15).round(2).to_string())

# ---------- 3. jobs per zone ----------
zc = pd.read_parquet("work/zones_core.parquet"); ze = pd.read_parquet("work/zones_ext.parquet"); b2e = pd.read_parquet("work/bg2ext.parquet")
W = pd.read_csv("raw/t/ma_wac_S000_JT00_2022.csv.gz", dtype={"w_geocode": str})
W["bg"] = W.w_geocode.str[:12]
cols = ["C000"] + [f"CNS{i:02d}" for i in range(1, 21)]
wb = W.groupby("bg")[cols].sum()
jc = wb.reindex(zc.GEOID).fillna(0).set_axis(zc.zid.values)
je = wb.join(b2e.set_index("GEOID").zid).groupby("zid")[cols].sum().reindex(ze.zid).fillna(0)
J = pd.concat([jc, je]); J.index.name = "zid"; J.to_parquet("work/jobs.parquet")
print("\njobs: core", int(jc.C000.sum()), "external", int(je.C000.sum()))
