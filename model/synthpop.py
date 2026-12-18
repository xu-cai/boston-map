"""Synthetic population for the Inner Core.

For each 2020 block group: take the ACS PUMS 2019-2023 households of its PUMA as seeds, reweight them
with iterative proportional updating (IPU) to the ACS 2020-2024 block-group marginals (household size,
income, vehicles, tenure; persons by age; employed persons), then draw the published number of
households. Group-quarters residents (mainly college dorms) are drawn from the PUMA's non-institutional
GQ records to fill the gap between total and household population.
"""
import numpy as np, pandas as pd

RNG = np.random.default_rng(42)
A = "raw/t/acs/"


def acs(t):
    d = pd.read_csv(A + t + ".dat", sep="|", dtype={"GEO_ID": str}, low_memory=False)
    d["GEOID"] = d.GEO_ID.str[-12:]
    return d.set_index("GEOID")


zones = pd.read_parquet("work/zones_core.parquet", columns=["zid", "GEOID", "town"])
rel = pd.read_csv("raw/t/tract_puma20.txt", dtype=str, encoding="utf-8-sig")
rel = rel[rel.STATEFP == "25"]
rel["tract"] = rel.STATEFP + rel.COUNTYFP + rel.TRACTCE
zones["PUMA"] = zones.GEOID.str[:11].map(rel.set_index("tract").PUMA5CE)
assert zones.PUMA.notna().all()

# ---------- block-group marginals ----------
e = lambda d, *cols: sum(d[f"{c[:6]}_E{c[6:]}"] for c in cols)
b11 = acs("b11016"); b19 = acs("b19001"); b25 = acs("b25044"); b01 = acs("b01001")
b23 = acs("b23025"); b08 = acs("b25008"); b03 = acs("b25003")
G = zones.GEOID
M = pd.DataFrame(index=G)
M["hh"] = b11.loc[G, "B11016_E001"].values
M["sz1"] = e(b11.loc[G], "B11016010"); M["sz2"] = e(b11.loc[G], "B11016003", "B11016011")
M["sz3"] = e(b11.loc[G], "B11016004", "B11016012")
M["sz4"] = M.hh - M.sz1 - M.sz2 - M.sz3
inc_bins = [range(2, 6), range(6, 11), range(11, 14), range(14, 16), [16], [17]]
for i, r in enumerate(inc_bins):
    M[f"inc{i}"] = sum(b19.loc[G, f"B19001_E{k:03d}"] for k in r)
for v in range(4):
    own = [f"B25044_E{3+v:03d}"] if v < 3 else ["B25044_E006", "B25044_E007", "B25044_E008"]
    ren = [f"B25044_E{10+v:03d}"] if v < 3 else ["B25044_E013", "B25044_E014", "B25044_E015"]
    M[f"veh{v}"] = sum(b25.loc[G, c] for c in own + ren)
M["own"] = b03.loc[G, "B25003_E002"].values; M["rent"] = b03.loc[G, "B25003_E003"].values
AGE = {"a0": [3], "a1": [4, 5, 6], "a2": [7, 8, 9, 10], "a3": [11, 12, 13, 14], "a4": range(15, 20), "a5": range(20, 26)}
for k, idx in AGE.items():
    M[k] = sum(b01.loc[G, f"B01001_E{i:03d}"] + b01.loc[G, f"B01001_E{i+24:03d}"] for i in idx)
M["pop"] = b01.loc[G, "B01001_E001"].values
M["hhpop"] = b08.loc[G, "B25008_E001"].values
M["emp"] = (b23.loc[G, "B23025_E004"] + b23.loc[G, "B23025_E006"]).values
M = M.fillna(0)

# ---------- PUMS seeds ----------
H = pd.read_csv("raw/t/pums/psam_h25.csv", usecols=["SERIALNO", "PUMA", "WGTP", "NP", "TYPEHUGQ", "TEN", "VEH", "HINCP", "ADJINC"],
                dtype={"SERIALNO": str, "PUMA": str})
P = pd.read_csv("raw/t/pums/psam_p25.csv", usecols=["SERIALNO", "SPORDER", "PUMA", "PWGTP", "AGEP", "ESR", "WKHP", "SCHG", "JWTRNS",
                "JWMNP", "JWAP", "JWDP", "COW", "PINCP", "DIS", "POWPUMA", "POWSP", "NAICSP", "SEX", "WKWN"],
                dtype={"SERIALNO": str, "PUMA": str, "POWPUMA": str, "NAICSP": str})
H["inc"] = H.HINCP * H.ADJINC / 1e6
hh = H[(H.TYPEHUGQ == 1) & (H.NP > 0)].copy()
hh["sz"] = hh.NP.clip(upper=4) - 1
hh["ic"] = np.digitize(hh.inc.fillna(0), [25e3, 50e3, 100e3, 150e3, 200e3])
hh["vc"] = hh.VEH.fillna(0).clip(upper=3).astype(int)
hh["own"] = hh.TEN.isin([1, 2]).astype(int)
P["ag"] = np.digitize(P.AGEP, [5, 18, 25, 45, 65])
P["emp"] = P.ESR.isin([1, 2, 4, 5]).astype(int)
pc = P.groupby("SERIALNO").agg(**{f"a{i}": ("ag", lambda s, i=i: (s == i).sum()) for i in range(6)}, emp=("emp", "sum"), n=("ag", "size"))
hh = hh.join(pc, on="SERIALNO").fillna(0)


def incidence(s):
    cols = [np.eye(4)[s.sz.values.astype(int)], np.eye(6)[s.ic.values], np.eye(4)[s.vc.values],
            np.stack([s.own.values, 1 - s.own.values], 1), s[[f"a{i}" for i in range(6)]].values, s[["emp"]].values]
    return np.hstack(cols).astype(float)


TCOLS = ["sz1", "sz2", "sz3", "sz4"] + [f"inc{i}" for i in range(6)] + [f"veh{v}" for v in range(4)] + ["own", "rent"] + list(AGE) + ["emp"]


def ipu(Ainc, w0, target, iters=60):
    w = w0.copy()
    for _ in range(iters):
        for k in range(Ainc.shape[1]):
            col = Ainc[:, k]; cur = col @ w
            if cur > 0 and target[k] > 0:
                m = col > 0; w[m] *= target[k] / cur
            elif target[k] == 0:
                w[col > 0] *= 0.5
        w = np.clip(w, w0 * 1e-3, None)
    return w


houses, persons = [], []
hid0 = 0
for p, zg in zones.groupby("PUMA"):
    seeds = hh[hh.PUMA == p].reset_index(drop=True)
    Ainc = incidence(seeds)
    pp = P[P.SERIALNO.isin(seeds.SERIALNO)]
    gq = P[(P.PUMA == p) & P.SERIALNO.isin(H.loc[H.TYPEHUGQ == 3, "SERIALNO"])]
    for _, z in zg.iterrows():
        t = M.loc[z.GEOID]
        nh = int(round(t.hh))
        if nh > 0:
            tgt = t[TCOLS].values.astype(float).copy()
            # age targets are for all residents: scale them to the household population
            share = t.hhpop / t["pop"] if t["pop"] > 0 else 1
            tgt[16:22] *= share
            w = ipu(Ainc, seeds.WGTP.values.astype(float), tgt)
            pick = RNG.choice(len(seeds), size=nh, p=w / w.sum())
            sel = seeds.iloc[pick][["SERIALNO", "NP", "inc", "vc", "VEH", "own"]].copy()
            sel["hid"] = np.arange(hid0, hid0 + nh); hid0 += nh
            sel["zid"] = z.zid
            houses.append(sel)
        ngq = int(round(max(t["pop"] - t.hhpop, 0)))
        if ngq > 0 and len(gq):
            g = gq.sample(ngq, replace=True, weights="PWGTP", random_state=int(RNG.integers(1e9)))
            gh = pd.DataFrame({"SERIALNO": g.SERIALNO.values, "NP": 1, "inc": 0.0, "vc": 0, "VEH": 0, "own": 0,
                               "hid": np.arange(hid0, hid0 + ngq), "zid": z.zid, "gq": 1})
            hid0 += ngq
            houses.append(gh); g = g.assign(hid=gh.hid.values); persons.append(g)
    print("PUMA", p, len(zg), "zones", flush=True)

HH = pd.concat(houses, ignore_index=True); HH["gq"] = HH.gq.fillna(0).astype(int)
# expand household persons
hp = HH[HH.gq == 0][["hid", "SERIALNO", "zid"]].merge(P, on="SERIALNO")
gp = pd.concat(persons, ignore_index=True).merge(HH[["hid", "zid"]], on="hid")
PER = pd.concat([hp, gp], ignore_index=True)
PER["pid"] = np.arange(len(PER))
# person type
emp = PER.ESR.isin([1, 2, 4, 5]); ft = emp & (PER.WKHP >= 35)
uni = PER.SCHG.isin([15, 16]); k12 = PER.SCHG.between(2, 14) | PER.AGEP.between(5, 17)
pt = np.select([PER.AGEP < 5, k12 & ~emp, ft, uni, emp, PER.AGEP >= 65], [6, 5, 0, 3, 1, 4], 2)
PER["ptype"] = pt  # 0 FT worker 1 PT worker 2 non-worker <65 3 univ student 4 retiree 5 school child 6 preschool
HH.to_parquet("work/households.parquet"); PER.to_parquet("work/persons.parquet")

# ---------- check against marginals ----------
z = HH.groupby("zid").size(); print("\nhouseholds", len(HH[HH.gq == 0]), "target", int(M.hh.sum()))
print("persons", len(PER), "target pop", int(M["pop"].sum()))
print("employed", int((PER.ESR.isin([1, 2, 4, 5])).sum()), "target", int(M.emp.sum()))
vh = HH[HH.gq == 0].vc.value_counts(normalize=True).sort_index(); tv = M[[f"veh{v}" for v in range(4)]].sum(); print("veh share", vh.round(3).tolist(), (tv / tv.sum()).round(3).tolist())
print("ptype", PER.ptype.value_counts().sort_index().to_dict())
by = PER.groupby("zid").size().reindex(zones.zid).values; r = np.corrcoef(by, M["pop"].values)[0, 1]; print("zone pop corr", round(r, 4))
