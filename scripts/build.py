"""Build page/data/*.json from raw OSM/Overpass + Bluebikes GBFS + curated places.
Run from project root: python3 scripts/build.py"""
import json, math, os, sys, re, base64, subprocess
sys.path.insert(0, os.path.dirname(__file__))
from places import P, N, TOURS
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
R = lambda f: json.load(open("raw/" + f))
r5 = lambda v: round(v, 5)

def dist(a, b):  # metres, (lat, lon)
    k = math.cos(math.radians(a[0]))
    return math.hypot((a[0] - b[0]) * 111320, (a[1] - b[1]) * 111320 * k)

def feat(geom, **p): return {"type": "Feature", "geometry": geom, "properties": p}
def fc(fs): return {"type": "FeatureCollection", "features": fs}
def line(g): return [[r5(q["lon"]), r5(q["lat"])] for q in g]

def simplify(pts, tol=4.0):  # Douglas-Peucker in metres
    if len(pts) < 3: return pts
    a, b = pts[0], pts[-1]; k = math.cos(math.radians(a[1])) * 111320
    ax, ay, bx, by = a[0] * k, a[1] * 111320, b[0] * k, b[1] * 111320
    dx, dy = bx - ax, by - ay; L = math.hypot(dx, dy) or 1e-9
    best, bi = 0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i][0] * k, pts[i][1] * 111320
        d = abs(dy * px - dx * py + bx * ay - by * ax) / L
        if d > best: best, bi = d, i
    if best <= tol: return [a, b]
    return simplify(pts[:bi + 1], tol)[:-1] + simplify(pts[bi:], tol)

# ---------------- transit lines ----------------
LINE = {"Red": ("Red Line", "#DA291C"), "Mattapan": ("Mattapan Trolley", "#DA291C"), "Orange": ("Orange Line", "#ED8B00"),
        "Blue": ("Blue Line", "#003DA5"), "Green-B": ("Green Line B", "#00843D"), "Green-C": ("Green Line C", "#00843D"),
        "Green-D": ("Green Line D", "#00843D"), "Green-E": ("Green Line E", "#00843D")}
seen, lines = set(), []
for e in R("transit.json")["elements"]:
    t = e["tags"]; ref = str(t.get("ref", "")); route = t.get("route")
    if route in ("subway", "light_rail") and ref in LINE: kind, (nm, col) = "subway", LINE[ref]; grp = ref.split("-")[0]
    elif route == "bus" and ref.startswith("SL"): kind, nm, col, grp = "silver", "Silver Line " + ref, "#7C878E", "Silver"
    elif route == "train": kind, nm, col, grp = "rail", "Commuter Rail " + ref.replace("CR-", ""), "#80276C", "Rail"
    elif route == "ferry": kind, nm, col, grp = "ferry", "Ferry " + ref, "#008EAA", "Ferry"
    else: continue
    for m in e["members"]:
        if m["type"] != "way" or m.get("role") or "geometry" not in m: continue
        key = (grp, m["ref"])
        if key in seen: continue
        seen.add(key)
        lines.append(feat({"type": "LineString", "coordinates": simplify(line(m["geometry"]))}, kind=kind, line=grp, name=nm, color=col))
print("transit segments", len(lines))

# stations: official MBTA parent stations (ids work with the live predictions API)
import glob as _g
RL = {"Red": "Red", "Orange": "Orange", "Blue": "Blue", "Green-B": "Green", "Green-C": "Green", "Green-D": "Green", "Green-E": "Green", "Mattapan": "Mattapan"}
ST = {}
for f in sorted(_g.glob("raw/mbta/r_*.json")):
    r = f[len("raw/mbta/r_"):-5]; ln = RL.get(r, "Silver")
    for x in json.load(open(f))["data"]:
        a = x["attributes"]; sid = x["id"]
        o = ST.setdefault(sid, dict(name=a["name"], lat=a["latitude"], lon=a["longitude"], lines=set(), routes=set(), wc=a.get("wheelchair_boarding") == 1, rail=False))
        o["lines"].add(ln); o["routes"].add(r)
crp = {}
for x in json.load(open("raw/mbta/cr.json"))["data"]:
    a = x["attributes"]; pid = (x["relationships"]["parent_station"]["data"] or {}).get("id", x["id"])
    crp.setdefault(pid, []).append((a["name"], a["latitude"], a["longitude"], a.get("wheelchair_boarding") == 1))
for pid, v in crp.items():
    if pid in ST: ST[pid]["rail"] = True; continue
    lat = sum(q[1] for q in v) / len(v); lon = sum(q[2] for q in v) / len(v)
    if not (42.27 < lat < 42.43 and -71.22 < lon < -70.94): continue
    ST[pid] = dict(name=v[0][0], lat=lat, lon=lon, lines=set(), routes=set(), wc=all(q[3] for q in v), rail=True)
order = ["Red", "Orange", "Blue", "Green", "Mattapan", "Silver"]
stations = []
for sid, o in ST.items():
    if not (42.2 < o["lat"] < 42.5 and -71.3 < o["lon"] < -70.85): continue
    ls = [l for l in order if l in o["lines"]]
    stations.append(feat({"type": "Point", "coordinates": [r5(o["lon"]), r5(o["lat"])]}, id=sid, name=o["name"], kind="subway" if ls and sid.startswith("place-") or ls and ls != ["Silver"] else ("silver" if ls else "rail"),
                         lines=",".join(ls), routes=",".join(sorted(o["routes"])), wc=int(o["wc"]), cr=int(o["rail"])))
print("stations", len(stations), {k: sum(1 for f in stations if f["properties"]["kind"] == k) for k in ("subway", "silver", "rail")})

# ---------------- trails ----------------
TR = {"Freedom Trail": ("walk", "#c8102e"), "Black Heritage Trail": ("walk", "#7a3e9d"), "Boston HarborWalk": ("walk", "#0077b6"),
      "Harborwalk Charlestown": ("walk", "#0077b6"), "Dr. Paul Dudley White Path": ("bike", "#2a9d8f"), "Minuteman Bikeway": ("bike", "#2a9d8f"),
      "Pierre Lallement Bike Path": ("bike", "#2a9d8f"), "Somerville Community Path": ("bike", "#2a9d8f"), "South Bay Harbor Trail": ("bike", "#2a9d8f"),
      "East Boston Greenway": ("bike", "#2a9d8f"), "Neponset River Greenway": ("bike", "#2a9d8f"), "Claire Saltonstall Bikeway": ("bike", "#2a9d8f")}
trails = []
for e in R("trails.json")["elements"]:
    nm = e["tags"].get("name")
    if nm not in TR: continue
    kind, col = TR[nm]
    for m in e["members"]:
        if m["type"] == "way" and "geometry" in m:
            trails.append(feat({"type": "LineString", "coordinates": simplify(line(m["geometry"]), 2)}, name=nm.replace("Harborwalk Charlestown", "Boston HarborWalk"), kind=kind, color=col))
print("trail segments", len(trails))

# ---------------- bluebikes ----------------
bb = [feat({"type": "Point", "coordinates": [r5(s["lon"]), r5(s["lat"])]}, name=s["name"], cap=s.get("capacity", 0))
      for s in R("bluebikes.json")["data"]["stations"] if 42.27 < s["lat"] < 42.43 and -71.21 < s["lon"] < -70.94]
print("bluebikes", len(bb))

# ---------------- OSM sights (secondary) ----------------
KEEP_T = {"museum": "museum", "attraction": "sight", "viewpoint": "view", "gallery": "museum", "artwork": "art"}
KEEP_H = {"memorial": "memorial", "monument": "memorial", "building": "history", "cemetery": "history", "house": "history",
          "maritime": "history", "ruins": "history", "district": None, "yes": "history", "heritage": "history", "theatre": "history", "church": "history"}
osm = []
for e in R("tourism.json")["elements"]:
    t = e["tags"]; nm = t.get("name")
    if not nm: continue
    k = KEEP_T.get(t.get("tourism")) or KEEP_H.get(t.get("historic"))
    if not k: continue
    lat, lon = (e["lat"], e["lon"]) if "lat" in e else (None, None)
    if lat is None:
        g = e.get("geometry") or [q for m in e.get("members", []) for q in m.get("geometry", [])]
        g = [q for q in g if q]
        if not g: continue
        lat = sum(q["lat"] for q in g) / len(g); lon = sum(q["lon"] for q in g) / len(g)
    p = dict(name=nm, k=k)
    for a in ("artist_name", "start_date", "inscription", "description", "website", "wikipedia", "memorial", "artwork_type", "opening_hours"):
        if t.get(a): p[a] = t[a][:300]
    osm.append(feat({"type": "Point", "coordinates": [r5(lon), r5(lat)]}, **p))
print("osm sights", len(osm))

# ---------------- curated places: snap to OSM by name ----------------
cand = []
for e in R("names.json")["elements"] + R("tourism.json")["elements"]:
    nm = e["tags"].get("name"); c = e.get("center") or ({"lat": e["lat"], "lon": e["lon"]} if "lat" in e else None)
    if nm and c: cand.append((nm.lower(), c["lat"], c["lon"], e["tags"]))
photos = json.load(open("raw/wiki/match.json")) if os.path.exists("raw/wiki/match.json") else {}
places, moved = [], []
for i, p in enumerate(P):
    lat, lon = p["ll"]; k = p["osm"].lower(); best = None
    for nm, la, lo, tg in cand:
        if k in nm:
            d = dist((lat, lon), (la, lo))
            if d < 400 and (best is None or d < best[0]): best = (d, la, lo, tg)
    web = None
    if best:
        moved.append((p["n"], round(best[0]))); lat, lon = best[1], best[2]
        web = best[3].get("website") or best[3].get("contact:website")
    pr = dict(id=i, name=p["n"], cat=p["c"], desc=p["d"], tip=p["t"])
    if p.get("ft"): pr["ft"] = p["ft"]
    if web: pr["web"] = web
    ph = photos.get(str(i))
    if ph and os.path.exists(f"docs/img/{i}.jpg"):
        pr.update(img=f"img/{i}.jpg", credit=f"{ph['artist'] or 'Wikimedia Commons'}, {ph['lic']}", src=ph["page"], wiki=ph["wiki"])
    places.append(feat({"type": "Point", "coordinates": [r5(lon), r5(lat)]}, **pr))
far = sorted(moved, key=lambda x: -x[1])[:12]
print(f"snapped {len(moved)}/{len(P)}; largest moves:", far)
print("not snapped:", [p["n"] for p in P if p["n"] not in {m[0] for m in moved}])
hoods = [feat({"type": "Point", "coordinates": [lo, la]}, name=n, desc=d) for n, la, lo, d in N]

# tours: legs + distance
byname = {f["properties"]["name"]: f for f in places}
tours = []
for t in TOURS:
    ids = [byname[s]["properties"]["id"] for s in t["stops"]]
    tours.append(dict(t, stops=ids))

out = dict(lines=fc(lines), stations=fc(stations), trails=fc(trails), bikes=fc(bb), osm=fc(osm),
           places=fc(places), hoods=fc(hoods), tours=tours)
os.makedirs("docs/data", exist_ok=True); os.makedirs("docs/tiles", exist_ok=True)
json.dump(out, open("docs/data/layers.json", "w"), separators=(",", ":"), ensure_ascii=False)
print("layers.json", os.path.getsize("docs/data/layers.json") // 1024, "KiB")
import shutil
for f in ("boston", "buildings"): shutil.copy(f"tiles/{f}.pmtiles", f"docs/tiles/{f}.pmtiles")
# glyph PBFs under the font names the basemap style asks for
for d, nm in (("NotoSansRegular", "Noto Sans Regular"), ("NotoSansMedium", "Noto Sans Medium"), ("NotoSansItalic", "Noto Sans Italic")):
    os.makedirs(f"docs/fonts/{nm}", exist_ok=True)
    for r in os.listdir(f"raw/fonts/{d}"): shutil.copy(f"raw/fonts/{d}/{r}", f"docs/fonts/{nm}/{r}")
