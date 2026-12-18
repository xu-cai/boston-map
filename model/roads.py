"""Road graph from OSM (motorway..unclassified) for car assignment, with zone connectors.

Edges carry length, free-flow speed, hourly capacity, class, name and bike-infrastructure flags.
Output work/road_nodes.parquet, work/road_edges.parquet, work/connectors.parquet.
"""
import json, re, numpy as np, pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

d = json.load(open("raw/t/roads.json"))
nodes = {e["id"]: (e["lon"], e["lat"]) for e in d["elements"] if e["type"] == "node"}
ways = [e for e in d["elements"] if e["type"] == "way"]
use = {}
for w in ways:
    for i, n in enumerate(w["nodes"]):
        use[n] = use.get(n, 0) + (2 if i in (0, len(w["nodes"]) - 1) else 1)
junction = {n for n, c in use.items() if c > 1}
ids = np.array(list(nodes)); ll = np.array([nodes[i] for i in ids])
tf = Transformer.from_crs(4326, 26986, always_xy=True)
X, Y = tf.transform(ll[:, 0], ll[:, 1]); pos = {i: k for k, i in enumerate(ids)}

FF = {"motorway": 96, "trunk": 64, "primary": 40, "secondary": 36, "tertiary": 32, "unclassified": 28}   # km/h free-flow, urban
CAP = {"motorway": 1900, "trunk": 1500, "primary": 800, "secondary": 700, "tertiary": 600, "unclassified": 450}  # veh/h/lane
LANES = {"motorway": 3, "trunk": 2, "primary": 2, "secondary": 1.5, "tertiary": 1, "unclassified": 1}


def mph(v):
    m = re.match(r"(\d+)\s*(mph)?", v or "")
    return int(m.group(1)) * 1.609 if m else None


rows = []
for w in ways:
    t = w.get("tags", {}); hw = t.get("highway", ""); link = hw.endswith("_link"); cls = hw.replace("_link", "")
    if cls not in FF:
        continue
    ow = t.get("oneway", "no"); oneway = ow in ("yes", "1", "true") or t.get("junction") == "roundabout" or cls == "motorway"
    rev = ow == "-1"
    try:
        lanes = float(str(t.get("lanes", "")).split(";")[0])
        lanes = lanes if oneway or rev else lanes / 2
    except ValueError:
        lanes = LANES[cls] if (oneway or rev) or cls in ("secondary", "tertiary", "unclassified") else LANES[cls]
    lanes = max(1.0, lanes)
    ms = mph(t.get("maxspeed"))
    ff = FF[cls] if ms is None else min(ms * (0.95 if cls in ("motorway", "trunk") else 0.8), FF[cls] * 1.3)
    if link:
        ff = min(ff, 50); lanes = 1
    cap = CAP[cls] * lanes * (0.9 if link else 1)
    cyc = " ".join(str(v) for k, v in t.items() if k.startswith("cycleway"))
    bike = 2 if "track" in cyc or "separate" in cyc else (1 if "lane" in cyc else 0)
    seg = [w["nodes"][0]]
    for n in w["nodes"][1:]:
        seg.append(n)
        if n in junction or n == w["nodes"][-1]:
            a, b = pos[seg[0]], pos[seg[-1]]
            idx = [pos[s] for s in seg]
            L = float(np.sum(np.hypot(np.diff(X[idx]), np.diff(Y[idx]))))
            geom = [nodes[s] for s in seg]
            for (u, v, g) in ([(b, a, geom[::-1])] if rev else [(a, b, geom)] + ([] if oneway else [(b, a, geom[::-1])])):
                rows.append((u, v, L, ff, cap, cls, link, t.get("name", t.get("ref", "")), bike, lanes, json.dumps([[round(p[0], 5), round(p[1], 5)] for p in g])))
            seg = [n]
E = pd.DataFrame(rows, columns=["u", "v", "len", "ff_kmh", "cap", "cls", "link", "name", "bike", "lanes", "geom"])
E = E[E.u != E.v]
# keep the largest strongly connected component
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
used = np.unique(np.r_[E.u, E.v]); remap = {o: i for i, o in enumerate(used)}
E["u"] = E.u.map(remap); E["v"] = E.v.map(remap)
n = len(used)
g = coo_matrix((np.ones(len(E)), (E.u, E.v)), shape=(n, n)).tocsr()
nc, lab = connected_components(g, directed=True, connection="strong")
big = np.bincount(lab).argmax(); keep = lab == big
E = E[keep[E.u] & keep[E.v]]
used2 = np.unique(np.r_[E.u, E.v]); remap2 = {o: i for i, o in enumerate(used2)}
E["u"] = E.u.map(remap2); E["v"] = E.v.map(remap2)
N = pd.DataFrame({"nid": np.arange(len(used2)), "x": X[used[used2]], "y": Y[used[used2]], "lon": ll[used[used2], 0], "lat": ll[used[used2], 1]})
E = E.reset_index(drop=True); E["eid"] = np.arange(len(E))
E["t0"] = E.len / (E.ff_kmh / 3.6)   # seconds
# zone connectors: each zone links to its 3 nearest non-motorway nodes (both directions)
zc = pd.read_parquet("work/zones_core.parquet"); ze = pd.read_parquet("work/zones_ext.parquet")
Z = pd.concat([zc[["zid", "x", "y"]], ze[["zid", "x", "y"]]])
ok = np.zeros(len(N), bool)
for c in ("u", "v"):
    ok[E.loc[~E.cls.isin(["motorway", "trunk"]) & ~E.link, c].values] = True
cand = N[ok]; tree = cKDTree(cand[["x", "y"]].values)
dd, ii = tree.query(Z[["x", "y"]].values, k=3)
C = pd.DataFrame({"zid": np.repeat(Z.zid.values, 3), "nid": cand.nid.values[ii.ravel()], "dist": dd.ravel()})
# local streets are not in the graph: connector time at 20 km/h on 1.3x crow-fly distance, plus 1 min
# external towns: their own roads are outside the graph; travel to the edge at 70 km/h, attach to any node
ext = C.zid.isin(ze.zid)
C.loc[~ext, "t"] = C.dist * 1.3 / (20 / 3.6) + 60
tree2 = cKDTree(N[["x", "y"]].values); d2, i2 = tree2.query(ze[["x", "y"]].values, k=3)
C = pd.concat([C[~ext], pd.DataFrame({"zid": np.repeat(ze.zid.values, 3), "nid": N.nid.values[i2.ravel()], "dist": d2.ravel(),
                                      "t": d2.ravel() * 1.3 / (70 / 3.6) + 60})], ignore_index=True)
N.to_parquet("work/road_nodes.parquet"); E.to_parquet("work/road_edges.parquet"); C.to_parquet("work/connectors.parquet")
print(len(N), "nodes", len(E), "edges", f"{E.len.sum()/1000:.0f} km (directed)")
print(E.groupby("cls").len.sum().div(1000).round(0).to_dict())
print("bike infra km", E[E.bike > 0].len.sum() / 2000)
