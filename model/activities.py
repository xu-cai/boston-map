"""Daily activity schedules for every synthetic resident.

Templates: NHTS 2017 weekday person-days in metros of 1M+ with rail (MSACAT 1, ~30k persons): the
full sequence of activities and clock times. Post-COVID levels come from NHTS 2022 (same metro class):
P(stay home all day) by person type and P(go to the workplace | worker). Each resident gets a template
from the cell (person type x car in household x income band), weighted by NHTS person weights.
Usual work-from-home varies by zone with ACS 2024 B08301 (worked from home).
Output work/activities.parquet: pid, seq, act, t_arr, t_dep (seconds after midnight).
"""
import numpy as np, pandas as pd

RNG = np.random.default_rng(7)
N17 = "raw/t/nhts17/"; N22 = "raw/t/nhts22/"
ACT = {"H": 0, "W": 1, "B": 2, "S": 3, "U": 4, "E": 5, "SH": 6, "M": 7, "ML": 8, "O": 9}
ACT_NAMES = {v: k for k, v in ACT.items()}   # home, work, business, school, univ, escort, shop, maint, meal, other/social


def purpose(why, ptype):
    if why in (1, 2): return ACT["H"]
    if why == 3: return ACT["W"]
    if why == 4: return ACT["B"]
    if why == 8: return ACT["S"] if ptype == 5 else ACT["U"]
    if why in (6, 9, 10): return ACT["E"]
    if why == 11: return ACT["SH"]
    if why in (12, 14, 18): return ACT["M"]
    if why == 13: return ACT["ML"]
    return ACT["O"]


def hhmm(v):
    v = int(v); return (v // 100) * 3600 + (v % 100) * 60


def ptype17(r):
    a = r.R_AGE
    if 0 <= a < 5: return 6
    if 5 <= a <= 17 and not (r.WORKER == 1 and r.WKFTPT == 1): return 5
    if r.WORKER == 1 and r.WKFTPT == 1: return 0
    if a >= 18 and r.PRMACT == 5: return 3
    if r.WORKER == 1: return 1
    if a >= 65: return 4
    return 2


# ---------- 2017 templates ----------
P = pd.read_csv(N17 + "perpub.csv", usecols=["HOUSEID", "PERSONID", "R_AGE", "WORKER", "WKFTPT", "PRMACT", "MSACAT", "TRAVDAY",
                                            "HHVEHCNT", "HHFAMINC", "WTPERFIN"])
P = P[(P.MSACAT == 1) & P.TRAVDAY.between(2, 6) & (P.R_AGE >= 0)].copy()
P["ptype"] = P.apply(ptype17, axis=1)
P["car"] = (P.HHVEHCNT > 0).astype(int)
P["inc"] = np.select([P.HHFAMINC.between(1, 5), P.HHFAMINC.between(6, 7)], [0, 1], 2)   # <$50k, 50-100k, 100k+ (missing -> high band)
T = pd.read_csv(N17 + "trippub.csv", usecols=["HOUSEID", "PERSONID", "TDTRPNUM", "STRTTIME", "ENDTIME", "WHYFROM", "WHYTO", "TRPTRANS", "TRPMILES", "MSACAT", "TRAVDAY"])
T = T[(T.MSACAT == 1) & T.TRAVDAY.between(2, 6)].sort_values(["HOUSEID", "PERSONID", "TDTRPNUM"])
key = lambda d: d.HOUSEID.astype(np.int64) * 100 + d.PERSONID
P["k"] = key(P); T["k"] = key(T)
pt = P.set_index("k").ptype
T = T[T.k.isin(P.k)]
tmpl_acts = {}   # k -> list of (act, t_arr, t_dep)
bad = set()
for k, g in T.groupby("k", sort=False):
    ty = pt[k]; acts = []
    if g.WHYFROM.iloc[0] not in (1, 2):
        bad.add(k); continue
    rows = g[["STRTTIME", "ENDTIME", "WHYTO"]].values
    # merge "change transport" stops (WHYTO 7) into the following trip
    cur_dep = None
    acts.append([ACT["H"], 0, hhmm(rows[0][0])])
    for i, (s, e, w) in enumerate(rows):
        if w == 7 and i < len(rows) - 1:
            continue
        acts.append([purpose(w, ty), hhmm(e), None])
        if i < len(rows) - 1:
            acts[-1][2] = hhmm(rows[i + 1][0])
    acts[-1][2] = 24 * 3600 + 3 * 3600
    if acts[-1][0] != ACT["H"]:
        bad.add(k); continue
    ok = all(a[1] <= a[2] for a in acts[1:])
    if not ok:
        bad.add(k); continue
    tmpl_acts[k] = acts
P["ntrips"] = P.k.map(T.groupby("k").size()).fillna(0).astype(int)
P = P[~P.k.isin(bad)]
P["has_work"] = P.k.map(lambda k: any(a[0] == ACT["W"] for a in tmpl_acts.get(k, []))).astype(bool)
P["home"] = P.ntrips == 0
print("2017 templates:", len(P), "persons;", int(P.home.sum()), "stay-home;", len(bad), "dropped (diary not home-based)")

# ---------- 2022 rates (same metro class) ----------
Q = pd.read_csv(N22 + "perv2pub.csv", usecols=["HOUSEID", "PERSONID", "R_AGE", "WORKER", "PRMACT", "MSACAT", "TRAVDAY", "WTPERFIN", "CNTTDTR", "STUDE"])
Q = Q[(Q.MSACAT == 1) & Q.TRAVDAY.between(2, 6)].copy()
T2 = pd.read_csv(N22 + "tripv2pub.csv", usecols=["HOUSEID", "PERSONID", "WHYTO", "MSACAT", "TRAVDAY"])
T2 = T2[(T2.MSACAT == 1) & T2.TRAVDAY.between(2, 6)]
Q["k"] = key(Q); T2["k"] = key(T2)
Q["work_trip"] = Q.k.isin(T2[T2.WHYTO == 3].k)
Q["school_trip"] = Q.k.isin(T2[T2.WHYTO == 8].k)
Q["home"] = ~Q.k.isin(T2.k)
Q["WKFTPT"] = 1
def ptype22(r):
    a = r.R_AGE
    if 0 <= a < 5: return 6
    if 5 <= a <= 17: return 5
    if r.WORKER == 1: return 0
    if a >= 18 and (r.PRMACT == 5 or r.school_trip): return 3
    if a >= 65: return 4
    return 2
Q["ptype"] = Q.apply(ptype22, axis=1)
w = lambda d, c: np.average(d[c], weights=d.WTPERFIN)
p_home22 = Q.groupby("ptype").apply(lambda d: w(d, "home"))
p_home17 = P.groupby("ptype").apply(lambda d: w(d, "home"))
wk22 = Q[(Q.WORKER == 1)]; wk17 = P[P.ptype.isin([0, 1])]
p_work22 = w(wk22, "work_trip"); p_work17 = w(wk17, "has_work")
print("P(stay home) 2017:", p_home17.round(3).to_dict()); print("P(stay home) 2022:", p_home22.round(3).to_dict())
print(f"P(trip to workplace | worker): 2017 {p_work17:.3f}  2022 {p_work22:.3f}  (n2022={len(wk22)})")

# ---------- assign templates to residents ----------
per = pd.read_parquet("work/persons.parquet", columns=["pid", "hid", "zid", "ptype", "AGEP"])
hh = pd.read_parquet("work/households.parquet", columns=["hid", "vc", "inc", "gq"])
per = per.merge(hh, on="hid")
per["car"] = (per.vc > 0).astype(int)
per["incb"] = np.select([per.inc < 50e3, per.inc < 100e3], [0, 1], 2)
per.loc[per.gq == 1, "incb"] = 0
# zone work-from-home share (ACS 2024 B08301: worked from home / workers)
b08 = pd.read_csv("raw/t/acs/b08301.dat", sep="|", dtype={"GEO_ID": str}); b08["GEOID"] = b08.GEO_ID.str[-12:]
zc = pd.read_parquet("work/zones_core.parquet", columns=["zid", "GEOID"])
f = zc.merge(b08, on="GEOID", how="left"); f["wfh"] = (f.B08301_E021 / f.B08301_E001).fillna(0.2).clip(0, 0.8)
wfh_z = f.set_index("zid").wfh
wfh_bar = np.average(wfh_z.reindex(per[per.ptype.isin([0, 1])].zid).values)
# P(commute today) = P(not a full-time home worker) x P(goes in | hybrid or on-site), the second factor
# chosen so the regional mean equals NHTS 2022's rail-metro rate
hyb = p_work22 / (1 - wfh_bar)
per["p_commute"] = np.where(per.ptype.isin([0, 1]), (1 - per.zid.map(wfh_z)) * hyb, 0).clip(0, 1)
print(f"ACS full-time WFH share among resident workers {wfh_bar:.3f}; on-site factor {hyb:.3f}")

P["cell"] = P.ptype * 100 + P.car * 10 + P.inc
groups = {c: d for c, d in P.groupby("cell")}
def pool(ptype, car, inc, cond):
    for c in [ptype * 100 + car * 10 + inc, ptype * 100 + car * 10 + (2 - inc), ptype * 100 + (1 - car) * 10 + inc]:
        d = groups.get(c)
        if d is not None:
            d = d[cond(d)]
            if len(d) >= 15:
                return d
    d = P[(P.ptype == ptype) & cond(P)]
    return d
out_pid, out_seq, out_act, out_ta, out_td = [], [], [], [], []
per["u_home"] = RNG.random(len(per)); per["u_com"] = RNG.random(len(per))
for (ty, car, inc), d in per.groupby(["ptype", "car", "incb"]):
    if ty == 6:
        continue   # under-5s travel as passengers with adults; not simulated as travellers
    ph = float(p_home22[ty]) if ty in p_home22 else float(p_home17[ty] * p_home22[0] / p_home17[0])
    is_home = d.u_home.values < ph
    if ty in (0, 1):
        com = (~is_home) & (d.u_com.values < d.p_commute.values / max(1 - ph, 1e-6))
        pools = {"com": pool(ty, car, inc, lambda x: x.has_work & ~x.home), "nocom": pool(ty, car, inc, lambda x: ~x.has_work & ~x.home)}
        sel = np.where(is_home, "home", np.where(com, "com", "nocom"))
    else:
        pools = {"go": pool(ty, car, inc, lambda x: ~x.home)}
        sel = np.where(is_home, "home", "go")
    pids = d.pid.values
    for kind, pl in pools.items():
        m = sel == kind
        if not m.any():
            continue
        wts = pl.WTPERFIN.values / pl.WTPERFIN.sum()
        pick = pl.k.values[RNG.choice(len(pl), size=int(m.sum()), p=wts)]
        for pid, k in zip(pids[m], pick):
            for s, (a, ta, td) in enumerate(tmpl_acts[k]):
                out_pid.append(pid); out_seq.append(s); out_act.append(a); out_ta.append(ta); out_td.append(td)
    for pid in pids[sel == "home"]:
        out_pid.append(pid); out_seq.append(0); out_act.append(0); out_ta.append(0); out_td.append(27 * 3600)
A = pd.DataFrame({"pid": np.array(out_pid, np.int32), "seq": np.array(out_seq, np.int16), "act": np.array(out_act, np.int8),
                  "t_arr": np.array(out_ta, np.int32), "t_dep": np.array(out_td, np.int32)}).sort_values(["pid", "seq"])
# jitter clock times by up to +-7 min so templates don't stack on the same minute (NHTS times are rounded)
j = RNG.integers(-420, 421, size=A.pid.nunique())
A["jit"] = A.pid.map(pd.Series(j, index=A.pid.unique()))
A["t_arr"] = np.where(A.seq > 0, A.t_arr.astype(np.int64) + A.jit, A.t_arr).astype(np.int32); A["t_dep"] = np.where(A.t_dep < 27 * 3600, A.t_dep.astype(np.int64) + A.jit, A.t_dep).astype(np.int32)
A = A.drop(columns="jit"); A.to_parquet("work/activities.parquet")
trips = A[A.seq > 0]
print(f"residents simulated: {A.pid.nunique():,}; trips/day {len(trips):,} = {len(trips)/A.pid.nunique():.2f} per person")
print("trips by purpose:", trips.act.map(ACT_NAMES).value_counts().to_dict())
