"""Validation of the calibrated base year against data NOT used in calibration.

1. Transit commute share by town (calibration only matched the region total) vs ACS 2020-24.
2. Weekday boardings by rapid-transit station vs MBTA Fall 2025 counts.
3. Weekday boardings by bus route vs MBTA Fall 2025 counts.
4. Mean commute time by town vs ACS B08303.
5. Rapid-transit boardings by hour vs MBTA Fall 2025.
Writes work/base/validation.json.
"""
import json, numpy as np, pandas as pd

B = "work/base/"
L = pd.read_parquet(B + "legs.parquet"); P = pd.read_parquet(B + "people.parquet")
T = np.load(B + "transit.npz")
zc = pd.read_parquet("work/zones_core.parquet"); RT = pd.read_parquet("work/routes.parquet"); S = pd.read_parquet("work/stops.parquet")
out = {}


def fit(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.corrcoef(a, b)[0, 1]
    return {"r": round(float(r), 3), "r2": round(float(r * r), 3), "rmse_pct": round(float(np.sqrt(np.mean((a - b) ** 2)) / np.mean(b) * 100), 1),
            "total_ratio": round(float(a.sum() / b.sum()), 3)}


# 1. transit commute share by town
res = P.hid.values[L.pi.values] >= 0
w = L[(L.act_to == 1) & res].drop_duplicates("pi")
town = zc.town.values[P.zid.values[w.pi.values]]
ms = pd.crosstab(town, np.select([w.tmode.isin([2, 3]), w.tmode == 0, w.tmode == 5, w.tmode == 4], ["PT", "DA", "WK", "BK"], "OT"), normalize="index")
b = pd.read_csv("raw/t/acs/b08301.dat", sep="|", dtype={"GEO_ID": str}); b["GEOID"] = b.GEO_ID.str[-12:]
z = zc[["GEOID", "town"]].merge(b, on="GEOID")
den = z.B08301_E001 - z.B08301_E021
acs = pd.DataFrame({"town": z.town, "PT": z.B08301_E010, "DA": z.B08301_E003, "WK": z.B08301_E019, "BK": z.B08301_E018, "den": den}).groupby("town").sum()
acs = acs[["PT", "DA", "WK", "BK"]].div(acs.den, axis=0)
tw = pd.DataFrame({f"model_{k}": ms[k] for k in ["PT", "DA", "WK", "BK"]}).join(acs.add_prefix("acs_"))
out["town_mode"] = {k: fit(tw[f"model_{k}"], tw[f"acs_{k}"]) for k in ["PT", "DA", "WK", "BK"]}
out["town_table"] = tw.round(3).reset_index().rename(columns={"index": "town"}).to_dict("records")
print("1. commute share by town (model vs ACS):", out["town_mode"])
print(tw[["model_PT", "acs_PT", "model_DA", "acs_DA"]].round(3).sort_values("acs_PT").to_string())

# 2. station boardings (subway + light rail parents)
sb = pd.Series(T["stop_board"], index=S.index)
S["par"] = S.parent_station.fillna(S.stop_id)
rail_stop = S.vehicle_type.fillna("3").astype(float).isin([0, 1])
mod = sb[rail_stop.values].groupby(S.par[rail_stop].values).sum()
RH = pd.read_csv("raw/t/mbta/rail_hour_2025.csv")
RH = RH[RH.day_type_name == "Weekday"]
obs = RH.groupby("parent_station").average_ons.sum()
st = pd.DataFrame({"model": mod, "obs": obs}).dropna()
st = st[st.obs > 0]
st["name"] = S.drop_duplicates("par").set_index("par").reindex(st.index).stop_name.values
out["stations"] = fit(st.model, st.obs)
out["station_table"] = st.sort_values("obs", ascending=False).round(0).reset_index().rename(columns={"index": "id"}).to_dict("records")
print("\n2. rapid-transit station boardings:", out["stations"])
print(st.sort_values("obs", ascending=False).head(12).round(0).to_string())

# 3. bus route boardings
rb = pd.Series(T["route_board"], index=RT.index).groupby(RT.gtfs_route).sum()
Bz = pd.read_csv("raw/t/mbta/MBTA_Bus_Ridership_by_Trip_Season_Route_Line_and_Stop_Fall_2025.csv", dtype={"GTFS route_id": str},
                 usecols=["GTFS route_id", "Day Type", "Boardings"])
Bz = Bz[Bz["Day Type"] == "Wkdy"].groupby("GTFS route_id").Boardings.sum()
br = pd.DataFrame({"model": rb, "obs": Bz}).dropna(); br = br[br.obs > 50]
out["bus_routes"] = fit(br.model, br.obs)
out["bus_table"] = br.sort_values("obs", ascending=False).round(0).reset_index().rename(columns={"index": "route"}).to_dict("records")
print("\n3. bus route boardings:", out["bus_routes"], "routes:", len(br))
print(br.sort_values("obs", ascending=False).head(12).round(0).to_string())

# 4. commute time by town (ACS B08303 bins midpoints)
c = pd.read_csv("raw/t/acs/b08303.dat", sep="|", dtype={"GEO_ID": str}); c["GEOID"] = c.GEO_ID.str[-12:]
mid = [2.5, 7, 12, 17, 22, 27, 32, 37, 42, 52, 74.5, 100]
cz = zc[["GEOID", "town"]].merge(c, on="GEOID")
num = sum(cz[f"B08303_E{i+2:03d}"] * m for i, m in enumerate(mid)); den = sum(cz[f"B08303_E{i+2:03d}"] for i in range(12))
acs_t = (num.groupby(cz.town).sum() / den.groupby(cz.town).sum())
mt = pd.Series(w.tt.values, index=town).groupby(level=0).mean()
ct = pd.DataFrame({"model": mt, "acs": acs_t}).dropna()
out["commute_time"] = fit(ct.model, ct.acs); out["commute_time"]["model_mean"] = round(float(np.nanmean(w.tt)), 1)
out["commute_time"]["acs_mean"] = round(float(num.sum() / den.sum()), 1)
print("\n4. mean commute time by town (min):", out["commute_time"])

# 5. hourly profile, rapid transit station entries
tl = L[L.tmode.isin([2, 3])]
hm = (tl.t_dep // 3600).clip(upper=26).value_counts().sort_index()
ho = RH.assign(h=RH.hour_of_service.str[:2].astype(int)).groupby("h").average_ons.sum()
hp = pd.DataFrame({"model": hm / hm.sum(), "obs": ho / ho.sum()}).fillna(0)
out["hourly"] = fit(hp.model, hp.obs); out["hourly_table"] = hp.round(4).reset_index().rename(columns={"index": "hour"}).to_dict("records")
print("\n5. hourly profile:", out["hourly"])
json.dump(out, open(B + "validation.json", "w"), indent=1, default=float)
