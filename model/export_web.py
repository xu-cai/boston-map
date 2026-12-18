"""Export model results to docs/transport/data for the web page.

  python model/export_web.py static          # geometry: roads, zones, stops, routes (once)
  python model/export_web.py layers NAME     # per-scenario binary layers (road hours, vehicles, zones)
  python model/export_web.py summary         # all scenario indicators + validation + phase 1 tables
"""
import sys, os, json, pickle, glob
import numpy as np, pandas as pd, geopandas as gpd
sys.path.insert(0, os.path.dirname(__file__))

OUT = "docs/transport/data/"
os.makedirs(OUT, exist_ok=True)
HOURS = list(range(5, 24))


def r5(a):
    return [[round(x, 5), round(y, 5)] for x, y in a]


def static():
    E = pd.read_parquet("work/road_edges.parquet")
    # undirected segments: pair directions sharing the same end nodes
    E["a"] = np.minimum(E.u, E.v); E["b"] = np.maximum(E.u, E.v)
    E["key"] = E.a.astype(str) + "_" + E.b.astype(str) + "_" + E.len.round(0).astype(str)
    seg = E.groupby("key").agg(geom=("geom", "first"), cls=("cls", "first"), name=("name", "first"), e1=("eid", "first"),
                               e2=("eid", lambda s: s.iloc[1] if len(s) > 1 else -1), bike=("bike", "max"), lanes=("lanes", "max"))
    seg = seg.reset_index(drop=True)
    seg.to_parquet("work/web_segments.parquet")
    feats = [{"type": "Feature", "properties": {"i": i, "c": {"motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4}.get(r.cls, 5),
                                                "n": r.name or "", "bk": int(r.bike)},
              "geometry": {"type": "LineString", "coordinates": json.loads(r.geom)}} for i, r in enumerate(seg.itertuples())]
    json.dump({"type": "FeatureCollection", "features": feats}, open(OUT + "roads.geojson", "w"), separators=(",", ":"))
    # zones
    zc = gpd.read_parquet("work/zones_core.parquet").to_crs(4326)
    zc["geometry"] = zc.geometry.simplify(0.0002, preserve_topology=True)
    zc[["zid", "town", "geometry"]].to_file(OUT + "zones.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)
    print("segments", len(seg), "zones", len(zc))


CAP = {"Red": 978, "Orange": 846, "Blue": 516, "Mattapan": 73}


def vehicle_capacity(RT):
    g = RT.gtfs_route.astype(str)
    cap = np.select([g.str.startswith("Red"), g == "Orange", g == "Blue", g.str.startswith("Green"), g == "Mattapan", RT.type == 2, RT.type == 4,
                     g.isin(["741", "742", "743", "746", "749", "751"])], [978, 846, 516, 200, 73, 1140, 149, 80], 55)
    return cap


def layers(name):
    seg = pd.read_parquet("work/web_segments.parquet")
    L = np.load(f"work/scen/{name}_layers.npz")
    import roadnet as RN
    g, E = RN.build()
    m = g["eid"] >= 0
    nE = int(g["eid"].max()) + 1
    t0 = np.zeros(nE); t0[g["eid"][m]] = g["t0"][m]
    vol = np.zeros((len(HOURS), len(seg)), np.uint16); rat = np.zeros((len(HOURS), len(seg)), np.uint8)
    e1 = seg.e1.values; e2 = seg.e2.values; has2 = e2 >= 0
    for k, h in enumerate(HOURS):
        x = np.zeros(nE); t = np.zeros(nE)
        x[g["eid"][m]] = L[f"x{h}"][m]; t[g["eid"][m]] = L[f"t{h}"][m]
        v = x[e1] + np.where(has2, x[np.maximum(e2, 0)], 0)
        r1 = t[e1] / np.maximum(t0[e1], 1e-6); r2 = np.where(has2, t[np.maximum(e2, 0)] / np.maximum(t0[np.maximum(e2, 0)], 1e-6), 0)
        vol[k] = np.clip(v / 10, 0, 65535).astype(np.uint16)
        rat[k] = np.clip(np.maximum(r1, r2) * 20, 0, 255).astype(np.uint8)
    with open(OUT + f"roads_{name}.bin", "wb") as f:
        f.write(np.array([len(HOURS), len(seg)], np.uint32).tobytes()); f.write(vol.tobytes()); f.write(rat.tobytes())
    # transit vehicles: every trip with stop times and modelled on-board load per segment
    T = pickle.load(open(f"work/scen/{name}_tz.pkl", "rb")); z, RT, S = T["tz"], T["RT"], T["S"]
    seg_load = L["seg_load"]
    cap = vehicle_capacity(RT)
    n = np.diff(z["R_off"]); nt = np.diff(z["R_trip_off"])
    head, body = [], []
    for r in range(len(RT)):
        a = z["R_data_off"][r]
        ss = z["R_stops"][z["R_off"][r]:z["R_off"][r + 1]]
        for j in range(nt[r]):
            o = a + j * n[r]
            dep = z["T_dep"][o:o + n[r]]; arr = z["T_arr"][o:o + n[r]]
            t0_ = int(dep[0])
            if arr[-1] < 4 * 3600 or t0_ > 26 * 3600:
                continue
            ld = seg_load[o:o + n[r]]
            head.append((r, len(body), n[r], t0_))
            for i in range(n[r]):
                body.append((int(ss[i]), int(min(max(arr[i] - t0_, 0), 65535)), int(min(max(dep[i] - t0_, 0), 65535)), int(min(ld[i], 65535))))
    hd = np.array(head, np.uint32); bd = np.array(body, np.uint16)
    with open(OUT + f"vehicles_{name}.bin", "wb") as f:
        f.write(np.array([len(hd), len(bd)], np.uint32).tobytes()); f.write(hd.tobytes()); f.write(bd.tobytes())
    routes = pd.read_csv("raw/t/gtfs/routes.txt", dtype=str).set_index("route_id")
    col = RT.gtfs_route.map(routes.route_color).fillna("8a5a9e" if True else "").values
    rmeta = [{"n": str(RT.name.values[r]), "g": str(RT.gtfs_route.values[r]), "t": int(RT.type.values[r]), "c": "#" + str(col[r]), "cap": int(cap[r])}
             for r in range(len(RT))]
    smeta = {"lon": [round(float(v), 5) for v in S.stop_lon.astype(float)], "lat": [round(float(v), 5) for v in S.stop_lat.astype(float)],
             "name": S.stop_name.fillna("").tolist(), "board": [int(v) for v in L["stop_board"]]}
    json.dump({"routes": rmeta, "stops": smeta}, open(OUT + f"transit_{name}.json", "w"), separators=(",", ":"))
    # zone indicators from legs (residents, by home zone)
    pv = pickle.load(open(f"work/scen/{name}.pkl", "rb"))
    zs = pv["_zone_shares"]
    json.dump({"acc45": [int(v) for v in pv["_acc45"]], "pt": [round(float(v), 3) for v in zs[:, 0]], "car": [round(float(v), 3) for v in zs[:, 1]],
               "act": [round(float(v), 3) for v in zs[:, 2]]}, open(OUT + f"zones_{name}.json", "w"), separators=(",", ":"))
    print(name, "segments", len(seg), "vehicles", len(hd), "stop-times", len(bd))


def zone_table(name, M=None):
    pass


def summary():
    S = {}
    import optimise as O
    for d in O.load_runs():                  # homes-near-stations runs are shown against spread-out growth
        S[d["name"]] = d
    val = json.load(open("work/base/validation.json"))
    import scenarios as SC
    opts = {k: {"label": v["label"], "levels": v["levels"]} for k, v in SC.OPTIONS.items()}
    out = {"scenarios": S, "validation": val, "options": opts, "costs": SC.COSTS}
    if os.path.exists("work/opt/pareto.json"):
        out["pareto"] = json.load(open("work/opt/pareto.json"))
    if os.path.exists("work/opt/surrogate.json"):
        out["surrogate"] = json.load(open("work/opt/surrogate.json"))
        out["surrogate"]["cost"] = {f"{k}:{lv}": v for (k, lv), v in O.cost_table().items()}
    if os.path.exists("work/opt/verify.json"):
        out["picks"] = json.load(open("work/opt/verify.json"))
    if os.path.exists("work/opt/check.json"):
        out["check"] = json.load(open("work/opt/check.json"))
    out["layers"] = sorted(os.path.basename(p)[8:-5] for p in glob.glob(OUT + "transit_*.json"))
    c = pd.read_csv("work/p1/bus_corridors.csv").head(20)
    out["bus_corridors"] = c.round(2).to_dict("records")
    json.dump(out, open(OUT + "summary.json", "w"), separators=(",", ":"), default=float)
    print("scenarios:", len(S))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "static": static()
    elif cmd == "layers": layers(sys.argv[2])
    elif cmd == "summary": summary()
