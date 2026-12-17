"""Merge official building footprints with heights into one tileset.
Boston: BPDA Building Roofprints (raw/bpda/p*.json, 128,621 roof parts, heights in ft).
Cambridge: City GIS basemap buildings (raw/cambridge/bld.geojson, heights in ft above ground).
Elsewhere: OSM buildings decoded from the Protomaps z15 tiles (height where tagged, else 9 m),
dropped where they overlap an official footprint.
Output: tiles/buildings.pmtiles (layer 'b': h, base, use, name, addr, nb, src).
Run with the Zürich venv python (geopandas)."""
import glob, json, math, os, subprocess, sys, collections
import geopandas as gpd, pandas as pd
from shapely.geometry import shape, box
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
TMP = "tmp"; os.makedirs(TMP, exist_ok=True)

# ---- Boston (BPDA) ----
fs = []
for f in sorted(glob.glob("raw/bpda/p*.json")): fs += json.load(open(f))["features"]
bos = gpd.GeoDataFrame.from_features(fs, crs=4326)
print("BPDA parts", len(bos), "null heights", bos.Bld_Height_Ft.isna().sum())
print(collections.Counter(bos.Bld_Use).most_common(30))
bos["h"] = (bos.Bld_Height_Ft.fillna(30).clip(lower=8) * 0.3048).round(1)
bos = gpd.GeoDataFrame(dict(h=bos.h, base=0.0, use=bos.Bld_Use.fillna(""), name=bos.Name.fillna(""), addr=bos.Address.fillna("").str.replace(", Boston, MA ", " ", regex=False),
                            nb=bos.Neighborhood.fillna(""), src="Boston BPDA"), geometry=bos.geometry, crs=4326)

# ---- Cambridge ----
cam = gpd.read_file("raw/cambridge/bld.geojson")
cam = cam[cam.TYPE.isin(["BLDG", "OUTBLDG", "MOBILE", "CONSTRUCT", "GAS-STATION"])]
top = cam.TOP_GL.fillna(cam.ELEV_GL).fillna(25); eave = cam.ELEV_GL.fillna(top)
cam = gpd.GeoDataFrame(dict(h=((top + eave) / 2 * 0.3048).clip(lower=2.5).round(1), base=0.0, use=cam.TYPE.map({"OUTBLDG": "Outbuilding"}).fillna(""), name="", addr="",
                            nb="Cambridge", src="City of Cambridge"), geometry=cam.geometry.to_crs(4326) if cam.crs and cam.crs.to_epsg() != 4326 else cam.geometry, crs=4326)
print("Cambridge", len(cam), "max h", cam.h.max())

# ---- OSM from the basemap archive (z15) ----
h = json.loads(subprocess.run(["pmtiles", "show", "--header-json", "tiles/boston.pmtiles"], capture_output=True, text=True).stdout)
w, s, e, n = h["bounds"]
def tile(lon, lat, z=15):
    k = 2 ** z; return int((lon + 180) / 360 * k), int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * k)
x0, y0 = tile(w, n); x1, y1 = tile(e, s)
osm = []
for x in range(x0, x1 + 1):
    for y in range(y0, y1 + 1):
        b = subprocess.run(["pmtiles", "tile", "tiles/boston.pmtiles", "15", str(x), str(y)], capture_output=True).stdout
        if not b: continue
        k = 2 ** 15; lon0, lon1 = x / k * 360 - 180, (x + 1) / k * 360 - 180
        lat = lambda yy: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yy / k)))); tb = box(lon0, lat(y + 1), lon1, lat(y))
        p = f"{TMP}/t.pbf"; open(p, "wb").write(b)
        d = json.loads(subprocess.run(["tippecanoe-decode", p, "15", str(x), str(y)], capture_output=True, text=True).stdout or '{"features":[]}')
        for L in d["features"]:
            if L["properties"]["layer"] != "buildings": continue
            for f in L["features"]:
                if f["geometry"]["type"] in ("Polygon", "MultiPolygon"):
                    pr = f["properties"]; g = shape(f["geometry"]).buffer(0).intersection(tb)
                    if g.area > 0: osm.append(dict(h=float(pr.get("height") or 9), base=float(pr.get("min_height") or 0), geometry=g))
osm = gpd.GeoDataFrame(osm, crs=4326)
off = pd.concat([bos.geometry, cam.geometry])
hit = gpd.sjoin(osm, gpd.GeoDataFrame(geometry=off.values, crs=4326), predicate="intersects", how="inner").index.unique()
osm = osm.drop(hit)
osm = osm.assign(use="", name="", addr="", nb="", src="OpenStreetMap")
print("OSM kept", len(osm), "dropped", len(hit))

allb = pd.concat([bos, cam, osm], ignore_index=True)
allb = allb[allb.geometry.notna() & ~allb.geometry.is_empty]
allb.to_file(f"{TMP}/buildings.geojsonseq", driver="GeoJSONSeq")
subprocess.run(["tippecanoe", "-o", "tiles/buildings.pmtiles", "--force", "-l", "b", "-Z13", "-z16", "--drop-densest-as-needed", "--extend-zooms-if-still-dropping",
                "--no-tile-size-limit", "-x", "nb", "--coalesce-densest-as-needed", "-P", f"{TMP}/buildings.geojsonseq"], check=True)
print("buildings.pmtiles", os.path.getsize("tiles/buildings.pmtiles") // 2**20, "MiB")
