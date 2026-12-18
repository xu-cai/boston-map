"""Zones: 2020 block groups in MAPC's 22-town Inner Core, plus external zones (other MA towns)."""
import geopandas as gpd, pandas as pd, numpy as np
CORE = ["Arlington","Belmont","Boston","Brookline","Cambridge","Chelsea","Dedham","Everett","Lynn",
        "Malden","Medford","Melrose","Milton","Needham","Newton","Quincy","Revere","Saugus",
        "Somerville","Waltham","Watertown","Winthrop"]
cs = gpd.read_file("zip://raw/t/tl_2024_25_cousub.zip").to_crs(26986)   # MA State Plane (m)
cs = cs[cs.ALAND > 0]; cs["NAME"] = cs.NAME.str.replace(" Town$", "", regex=True)
bg = gpd.read_file("zip://raw/t/tl_2024_25_bg.zip").to_crs(26986)
bg = bg[bg.ALAND > 0]
pt = bg.copy(); pt["geometry"] = bg.representative_point()
j = gpd.sjoin(pt[["GEOID", "geometry"]], cs[["NAME", "COUNTYFP", "geometry"]], predicate="within")
bg = bg.merge(j[["GEOID", "NAME"]].rename(columns={"NAME": "town"}), on="GEOID")
core = bg[bg.town.isin(CORE)].copy()
missing = set(CORE) - set(core.town); assert not missing, missing
core["x"] = core.representative_point().x; core["y"] = core.representative_point().y
core["area_km2"] = core.ALAND / 1e6
core = core.sort_values("GEOID").reset_index(drop=True); core["zid"] = np.arange(len(core))
ext = cs[~cs.NAME.isin(CORE)].copy().rename(columns={"NAME": "town"})
ext["x"] = ext.representative_point().x; ext["y"] = ext.representative_point().y
ext = ext.sort_values("GEOID").reset_index(drop=True); ext["zid"] = len(core) + np.arange(len(ext))
core[["zid","GEOID","town","x","y","area_km2","geometry"]].to_parquet("work/zones_core.parquet")
ext[["zid","GEOID","town","x","y","geometry"]].to_parquet("work/zones_ext.parquet")
# block group -> external zone lookup (for LODES homes/work outside the core)
bg2ext = bg[~bg.town.isin(CORE)][["GEOID","town"]].merge(ext[["town","zid"]], on="town")
bg2ext.to_parquet("work/bg2ext.parquet")
print(len(core), "core zones;", len(ext), "external zones")
print(core.groupby("town").size().sort_values(ascending=False).to_string())
