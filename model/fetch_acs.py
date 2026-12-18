"""ACS 5-year block-group tables for the four inner-core counties (Census API, no key)."""
import json, urllib.request, sys, pandas as pd
YEAR = sys.argv[1] if len(sys.argv) > 1 else "2024"
TABLES = ["B01001", "B11016", "B19001", "B25044", "B08301", "B08303", "B23025", "B14001", "B25003"]
COUNTIES = ["025", "017", "021", "009"]  # Suffolk, Middlesex, Norfolk, Essex
out = []
for t in TABLES:
    frames = []
    for c in COUNTIES:
        url = (f"https://api.census.gov/data/{YEAR}/acs/acs5?get=group({t})"
               f"&for=block%20group:*&in=state:25&in=county:{c}&in=tract:*")
        rows = json.load(urllib.request.urlopen(url, timeout=120))
        df = pd.DataFrame(rows[1:], columns=rows[0])
        keep = [k for k in df.columns if k.endswith("E") and k.startswith(t + "_")]
        df["GEOID"] = df.state + df.county + df.tract + df["block group"]
        frames.append(df[["GEOID"] + keep])
    d = pd.concat(frames).set_index("GEOID").apply(pd.to_numeric, errors="coerce")
    out.append(d); print(t, d.shape, flush=True)
pd.concat(out, axis=1).to_parquet("raw/t/acs_bg.parquet")
