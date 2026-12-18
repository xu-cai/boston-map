"""Workplaces, schools and campuses, plus commuters who live outside the Inner Core.

- Workplace: drawn from the resident's home block group's LODES 2022 primary-job flows (JT01), so the
  home-to-work pattern is the observed one. Work outside the Inner Core goes to the external town zone.
- K-12 school: education-sector jobs (LODES CNS15) as attractor, 2.5 km distance decay, same town
  (Massachusetts public schools are assigned by municipality).
- University: CNS15 jobs in the Inner Core with a 6 km decay (dorm residents already live on campus).
- In-commuters: LODES flows from homes elsewhere in Massachusetts (and out-of-state, via border towns)
  to Inner Core workplaces, each going in on a given weekday with NHTS 2022's on-site probability.
Outputs work/persons_loc.parquet (pid, work_z, school_z) and work/incommuters.parquet + their activities.
"""
import numpy as np, pandas as pd

RNG = np.random.default_rng(11)
zc = pd.read_parquet("work/zones_core.parquet"); ze = pd.read_parquet("work/zones_ext.parquet"); b2e = pd.read_parquet("work/bg2ext.parquet")
nC = len(zc); bg2z = pd.concat([zc.set_index("GEOID").zid, b2e.set_index("GEOID").zid])
X = np.r_[zc.x, ze.x]; Y = np.r_[zc.y, ze.y]
J = pd.read_parquet("work/jobs.parquet")
per = pd.read_parquet("work/persons.parquet", columns=["pid", "hid", "zid", "ptype", "AGEP"])
acts = pd.read_parquet("work/activities.parquet")
gb = pd.read_parquet("work/zones_core.parquet", columns=["zid", "GEOID"]).set_index("zid").GEOID

# ---------- LODES OD (primary jobs) ----------
od = pd.concat([pd.read_csv(f"raw/t/ma_od_{k}_JT01_2022.csv.gz", dtype={"w_geocode": str, "h_geocode": str}, usecols=["w_geocode", "h_geocode", "S000"])
                for k in ("main", "aux")])
od["wbg"] = od.w_geocode.str[:12]; od["hbg"] = od.h_geocode.str[:12]
od["wz"] = od.wbg.map(bg2z)
od = od.dropna(subset=["wz"]); od["wz"] = od.wz.astype(int)
# ---------- residents' workplaces ----------
odc = od[od.hbg.isin(zc.GEOID)].groupby(["hbg", "wz"]).S000.sum().reset_index()
odc["hz"] = odc.hbg.map(zc.set_index("GEOID").zid)
work = per[per.ptype.isin([0, 1])][["pid", "zid"]]
work_z = pd.Series(-1, index=work.pid.values)
flows = {z: (d.wz.values, d.S000.values / d.S000.sum()) for z, d in odc.groupby("hz")}
allw = J.C000.values / J.C000.sum()
for z, d in work.groupby("zid"):
    if z in flows:
        w, p = flows[z]
    else:  # no recorded flows: jobs with 10 km decay
        dd = np.hypot(X - X[z], Y - Y[z]); p = J.C000.values * np.exp(-dd / 10000); w = np.arange(len(p)); p = p / p.sum()
    work_z[d.pid.values] = w[RNG.choice(len(w), size=len(d), p=p)]
# ---------- schools ----------
town = np.r_[zc.town.values, ze.town.values]
edu = J.CNS15.values.astype(float)
school_z = pd.Series(-1, index=per.pid.values)
for (z, ty), d in per[per.ptype.isin([3, 5])].groupby(["zid", "ptype"]):
    dd = np.hypot(X[:nC] - X[z], Y[:nC] - Y[z])
    if ty == 5:
        p = (edu[:nC] + 1) * np.exp(-dd / 2500) * (town[:nC] == town[z])
    else:
        p = edu[:nC] * np.exp(-dd / 6000)
    p = p / p.sum()
    school_z[d.pid.values] = RNG.choice(nC, size=len(d), p=p)
L = pd.DataFrame({"pid": per.pid.values, "work_z": work_z.reindex(per.pid.values).fillna(-1).astype(int).values,
                  "school_z": school_z.reindex(per.pid.values).values.astype(int)})
L.to_parquet("work/persons_loc.parquet")
print("residents working in core:", int(((L.work_z >= 0) & (L.work_z < nC)).sum()), " outside:", int((L.work_z >= nC).sum()))

# ---------- in-commuters ----------
inn = od[(~od.hbg.isin(zc.GEOID)) & (od.wz < nC)].copy()
STATE_GATE = {"33": "Methuen", "44": "Attleboro", "09": "Sturbridge", "50": "Greenfield", "23": "Methuen", "36": "Pittsfield"}
inn["hz"] = inn.hbg.map(bg2z)
gate = ze.set_index("town").zid
miss = inn.hz.isna()
inn.loc[miss, "hz"] = inn.loc[miss, "hbg"].str[:2].map(STATE_GATE).map(gate)
inn = inn.dropna(subset=["hz"]); inn["hz"] = inn.hz.astype(int)
f = inn.groupby(["hz", "wz"]).S000.sum()
print("in-commuter jobs (LODES primary jobs, homes outside the Inner Core):", int(f.sum()))
# who goes in today: same NHTS 2022 / ACS logic as residents (mean P = 0.417 for workers incl. stay-home)
P_IN = 0.417
n = RNG.binomial(f.values.astype(int), P_IN)
ic = pd.DataFrame({"hz": np.repeat(f.index.get_level_values(0), n), "wz": np.repeat(f.index.get_level_values(1), n)})
ic["pid"] = 10_000_000 + np.arange(len(ic))
# schedule: arrival at work and departure home from residents' commute templates (first W arrival, last W departure)
wk = acts[acts.act == 1].groupby("pid").agg(t_arr=("t_arr", "min"), t_dep=("t_dep", "max"))
wk = wk[(wk.t_dep - wk.t_arr > 3 * 3600)]
s = wk.sample(len(ic), replace=True, random_state=3)
ic["t_arr"] = s.t_arr.values; ic["t_dep"] = s.t_dep.values
ic.to_parquet("work/incommuters.parquet")
print("in-commuters travelling today:", len(ic))
