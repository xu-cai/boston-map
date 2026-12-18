"""Activity-based model of a weekday in the Inner Core: destination, tour-mode and route choice with
congested roads (hourly) and loaded transit, iterated to a stable state.

Run:  python model/abm.py base            (baseline, calibrating constants)
      python model/abm.py <scenario.json>  (scenario, constants frozen)
"""
import sys, json, time, os
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, os.path.dirname(__file__))
import raptor as R, roadnet as RN

RNG = np.random.default_rng(2027)
MODES = ["DA", "SR", "WT", "DT", "BK", "WK", "TX", "SB"]
DA, SR, WT, DT, BK, WK, TX, SB = range(8)
PER_NAMES = ["EA", "AM", "MD", "PM", "EV"]
PER_HOURS = {0: [3, 4, 5], 1: [6, 7, 8], 2: [9, 10, 11, 12, 13, 14], 3: [15, 16, 17, 18], 4: [19, 20, 21, 22, 23, 24, 25, 26]}
HOURS = list(range(5, 24))            # hours assigned on the road network (others: free-flow)
TDEP = {0: np.arange(5 * 3600, 6 * 3600, 900), 1: np.arange(6 * 3600 + 1800, 9 * 3600, 600), 2: np.arange(9 * 3600 + 1800, 15 * 3600, 1200),
        3: np.arange(15 * 3600 + 1800, 19 * 3600, 600), 4: np.arange(19 * 3600, 23 * 3600, 1200)}

# ---------- parameters (literature values; constants are calibrated) ----------
B_IVT = -0.025                         # per in-vehicle minute
W_WALK, W_WAIT, W_XFER = 2.0, 2.0, 10.0  # transit: walk/wait weights, minutes per transfer
B_WALKMODE, B_BIKE = -0.065, -0.07     # per minute walking / cycling as a mode
VOT = np.array([12.0, 18.0, 28.0])     # $/h by income band (<50k, 50-100k, 100k+), ~50% of wage
BASE_FREE_ROUTES = ["23", "28", "29"]   # fare-free in the base timetable (City of Boston pilot)
OPCOST = 0.24 / 1609                   # $/m car operating cost: AAA 2025 fuel 13.0c + maintenance 11.0c per mile
OCC_SR = 2.3
TNC = (3.0, 1.5 / 1609, 0.30)          # $ base, $/m, $/min
DT_PARK = 6.0                          # $ parking at MBTA lots
BASE_LIF_TAKEUP = 0.15                 # share of eligible low-income riders enrolled in the reduced fare (updated from MBTA data)
RESP = {"motorway": 0.4, "trunk": 0.6}     # response of unmodelled traffic to modelled traffic on the same edge (others 0.7)
LAMBDA = {"B": 0.9, "E": 1.1, "SH": 1.0, "M": 0.9, "ML": 1.0, "O": 0.8}

ACT = {"H": 0, "W": 1, "B": 2, "S": 3, "U": 4, "E": 5, "SH": 6, "M": 7, "ML": 8, "O": 9}
FLEX = [2, 5, 6, 7, 8, 9]


def period_of(t):
    h = (t // 3600)
    return np.select([h < 6, h < 9, h < 15, h < 19], [0, 1, 2, 3], 4)


class World:
    def __init__(self, scen):
        self.scen = scen
        zc = pd.read_parquet("work/zones_core.parquet"); ze = pd.read_parquet("work/zones_ext.parquet")
        self.zc, self.ze = zc, ze
        self.nC = len(zc); self.nZ = len(zc) + len(ze)
        self.X = np.r_[zc.x, ze.x]; self.Y = np.r_[zc.y, ze.y]
        area = np.r_[zc.area_km2.values, np.full(len(ze), 50.0)]
        J = pd.read_parquet("work/jobs.parquet").sort_index()
        self.J = J
        pop = pd.read_parquet("work/persons.parquet", columns=["zid"]).zid.value_counts().reindex(range(self.nZ)).fillna(0).values
        self.pop = pop
        # parking price per day: $0 below 3k jobs/km2 rising (log) to $30 at 80k+ jobs/km2 (downtown, Back Bay, Kendall)
        dens = J.C000.values / np.maximum(area, 0.05)
        self.park_day = 30 * np.clip((np.log(np.maximum(dens, 1)) - np.log(3000)) / (np.log(80000) - np.log(3000)), 0, 1)
        self.park_day[self.nC:] = 0
        self.park_day *= scen.get("parking_mult", 1.0)
        # size terms for destination choice (core zones only)
        c = lambda k: J[k].values[:self.nC].astype(float)
        hh = pop[:self.nC]
        self.size = np.zeros((10, self.nC))
        self.size[2] = c("C000")
        self.size[5] = hh + 3 * c("CNS15")
        self.size[6] = c("CNS07") + 0.05 * hh
        self.size[7] = c("CNS16") + c("CNS19") + 0.2 * c("C000")
        self.size[8] = c("CNS18") + 0.02 * hh
        self.size[9] = c("CNS17") * 3 + c("CNS18") * 0.5 + 0.3 * hh
        self.lsize = np.log(self.size + 1e-3).astype(np.float32)
        # walk & intrazonal
        d = np.hypot(self.X[:, None] - self.X[None, :], self.Y[:, None] - self.Y[None, :]) * 1.3
        intra = np.sqrt(area * 1e6) * 0.5
        d[np.diag_indices(self.nZ)] = intra
        self.walk_m = d.astype(np.float32)
        self.intra = intra
        self._roads(); self._transit_static()

    # ---------- networks ----------
    def _roads(self):
        g, E = RN.build()
        s = self.scen
        self.g, self.E = g, E
        nE = len(E)
        # scenario road changes: capacity factors by edge id (bus lanes take a lane) and cordon tolls
        self.cap = g["cap"].copy(); self.toll = np.zeros_like(g["t0"])
        for eid, f in s.get("cap_factor", {}).items():
            self.cap[g["eid"] == int(eid)] *= f
        # background traffic not in the model (trucks, through trips, airport, visitors): share of capacity at peak
        self.kappa = {"motorway": 0.55, "trunk": 0.40, "primary": 0.30, "secondary": 0.25, "tertiary": 0.15, "unclassified": 0.10}
        self.kappa.update(s.get("kappa", {}))
        cls = np.full(len(g["u"]), "", object); m = g["eid"] >= 0
        cls[m] = E.cls.values[g["eid"][m]]
        self.edge_cls = cls
        # bike perceived time: 15 km/h, stress factor 1.6 on primary/secondary without infrastructure
        bike = np.zeros(len(g["u"])); bike[m] = E.bike.values[g["eid"][m]]
        for eid, b in s.get("bike_infra", {}).items():
            bike[g["eid"] == int(eid)] = b
        stress = np.where(np.isin(cls, ["primary", "secondary", "trunk"]), np.where(bike >= 2, 0.9, np.where(bike == 1, 1.15, 1.6)),
                          np.where(bike >= 1, 0.95, 1.1))
        wb = g["len"] / (15 / 3.6) * stress
        wb[np.isin(cls, ["motorway"])] = 1e7
        wb[g["eid"] < 0] = g["len"][g["eid"] < 0] / (13 / 3.6)
        T, D, _ = RN.skim_and_load(np.arange(self.nC, dtype=np.int32), g["off"], g["u"], g["v"], wb, g["len"], g["nN"], self.nZ, np.zeros((0, 0)), 15)
        T[np.arange(self.nC), np.arange(self.nC)] = self.intra[:self.nC] / (15 / 3.6)
        D[np.arange(self.nC), np.arange(self.nC)] = self.intra[:self.nC]
        self.bike_t = (T / 60).astype(np.float32); self.bike_d = D.astype(np.float32)
        # hourly road times start at free-flow
        self.edge_t = {h: g["t0"].copy() for h in HOURS}
        self.edge_x = {h: np.zeros_like(g["t0"]) for h in HOURS}

    def _transit_static(self):
        s = self.scen
        if "tt" in s:
            import transit_build as TB
            st, trips, stops, routes, crz, free = s["tt"]
            self.tt_tables = [st, trips, stops, routes, crz, free]
            self.tz, self.RT, S = TB.build(st, trips, stops, routes, crz, free)
            self.S = S
        else:
            self.tz = R.load()
            S = pd.read_parquet("work/stops.parquet"); self.S = S
            self.RT = pd.read_parquet("work/routes.parquet")
        self.R_type = self.RT.type.values.astype(np.int8)
        vt = S.vehicle_type.fillna("3").astype(float).astype(int).values
        drive = np.r_[np.zeros(self.nC, bool), np.ones(self.nZ - self.nC, bool)]
        self.acc = R.access_lists(self.X, self.Y, S, 1000, drive, 8000, vt != 3)
        # park-and-ride: MBTA parking facilities (GTFS facilities.txt) at rail/ferry stations, 10 km drive
        fac = pd.read_csv("raw/t/gtfs/facilities.txt", dtype=str)
        lots = set(fac[fac.facility_type == "parking-area"].stop_id)
        pr = (S.parent_station.isin(lots) | S.stop_id.isin(lots)).values & (vt != 3)
        self.dacc = R.access_lists(self.X, self.Y, S, 1000, np.ones(self.nZ, bool), 10000, pr)
        self.mult = np.ones(len(self.RT))
        # fares: scenario multipliers by fare class (0 bus, 1 subway, 2 CR, 3 ferry, 4/5 express), free routes
        self.fare_mult = np.array(s.get("fare_mult", [1, 1, 1, 1, 1, 1]), float)

    def bus_congestion_feedback(self, base_roads):
        """Re-time mixed-traffic bus segments from the change in road delay vs the base run."""
        import transit_build as TB
        g = self.g; m = g["eid"] >= 0
        nE = int(g["eid"].max()) + 1
        ratio = np.ones((19, nE))
        for k, h in enumerate(HOURS):
            tb = base_roads[f"t{h}"][m]; ts = self.edge_t[h][m]; t0 = g["t0"][m]
            r = np.where(tb - t0 > 1, (ts - t0) / np.maximum(tb - t0, 1e-6), 1.0)
            ratio[k, g["eid"][m]] = r      # both directions share an eid? no: eids are per direction; nearest edge is one of them
        st, trips, stops, routes, crz, free = self.tt_tables
        st = TB.congestion_response(st, ratio)
        bus = st.rtype == 3
        st = pd.concat([st[~bus], TB.retime(st[bus].copy())])
        self.tt_tables[0] = st
        self.tz, self.RT, _ = TB.build(st, trips, stops, routes, crz, free)
        self.R_type = self.RT.type.values.astype(np.int8)

    def _rargs(self, acc, egr):
        z = self.tz
        return (acc[0], acc[1], acc[2], egr[0], egr[1], egr[2])

    def transit_skims(self):
        z = self.tz; out = {}
        assert len(self.mult) == len(self.RT) == len(self.R_type), "per-route arrays out of step with the timetable"
        common = lambda: (z["R_stops"], z["R_off"], z["R_trip_off"], z["R_data_off"], z["T_arr"], z["T_dep"], z["SR_off"], z["SR"],
                          z["FP_off"], z["FP_to"], z["FP_t"], z["nS"], z["R_fare"], z["R_bit"], self.R_type, z["S_crz"], self.mult, 3 * 3600)
        allz = np.arange(self.nZ, dtype=np.int32); core = np.arange(self.nC, dtype=np.int32)
        for kind, (orig, a, e) in {"WT": (allz, self.acc, self.acc), "DTo": (core, self.dacc, self.acc), "DTi": (allz, self.acc, self.dacc)}.items():
            arr = []
            for p in range(5):
                res, cnt = R.skim(orig, TDEP[p].astype(np.int32), a[0], a[1], a[2], e[0], e[1], e[2], self.nZ, *common())
                arr.append(self._transit_fields(res, kind))
            out[kind] = np.stack(arr)          # [period, o, d, field]
        self.ts = out

    def _transit_fields(self, res, kind):
        """GT: generalized minutes (ivt + 2 walk + 2 wait (first wait capped at 15 min) + 10/transfer),
        fare, time, ivt on rail. Drive access/egress time counted as in-vehicle."""
        ivt, wait, walk, nx, fare, ivr, w1, tt = (res[..., 1] / 60, res[..., 2] / 60, res[..., 3] / 60, res[..., 4], res[..., 5], res[..., 7] / 60,
                                                   res[..., 8] / 60, res[..., 0] / 60)
        w1c = np.minimum(w1, 15) + 0.3 * np.maximum(w1 - 15, 0)
        gt = ivt + W_WALK * walk + W_WAIT * (w1c + wait - w1) + W_XFER * nx
        fm = self.fare_mult
        modes = res[..., 6].astype(int)
        f = fare * np.where(modes & 4, fm[2], np.where(modes & 2, fm[1], np.where(modes & 8, fm[3], fm[0])))
        out = np.stack([gt, f, tt, ivr], -1).astype(np.float32)
        out[~np.isfinite(tt)] = np.nan
        return out

    def car_skims(self):
        """Period car times from hourly congested edge times."""
        g = self.g; T = np.zeros((5, self.nZ, self.nZ), np.float32)
        allz = np.arange(self.nZ, dtype=np.int32)
        for p, hours in PER_HOURS.items():
            hs = [h for h in hours if h in self.edge_t]
            w = np.mean([self.edge_t[h] for h in hs], 0) if hs else g["t0"]
            t, d, _ = RN.skim_and_load(allz, g["off"], g["u"], g["v"], w + self.toll_time(p), g["len"], g["nN"], self.nZ, np.zeros((0, 0)), 15)
            T[p] = t / 60
            if p == 0:
                self.car_d = d.astype(np.float32)
        ii = np.arange(self.nZ)
        T[:, ii, ii] = (self.intra / (20 / 3.6) + 120) / 60
        self.car_d[ii, ii] = self.intra
        self.car_t = T
        # tolls on chosen paths: cordon charge applies if the trip ends inside the cordon from outside (scenario)
        cz = self.scen.get("cordon_zones")
        self.toll_od = np.zeros((5, self.nZ, self.nZ), np.float32)
        if cz:
            inside = np.zeros(self.nZ, bool); inside[cz] = True
            for p in range(5):
                self.toll_od[p][np.ix_(~inside, inside)] = self.scen["cordon_price"][p]

    def toll_time(self, p):
        return 0.0


# ---------- demand ----------
def load_people(W):
    per = pd.read_parquet("work/persons.parquet", columns=["pid", "hid", "zid", "ptype", "AGEP"])
    hh = pd.read_parquet("work/households.parquet", columns=["hid", "vc", "inc", "gq", "NP"])
    per = per.merge(hh, on="hid")
    loc = pd.read_parquet("work/persons_loc.parquet")
    per = per.merge(loc, on="pid")
    per["car"] = ((per.vc > 0) & (per.gq == 0)).astype(np.int8)
    per["incb"] = np.select([per.inc < 50e3, per.inc < 100e3], [0, 1], 2).astype(np.int8)
    per.loc[per.gq == 1, "incb"] = 0
    per["driver"] = (per.AGEP >= 16).astype(np.int8)
    # scenario: new homes near stations (transit-oriented development) — clone households into target zones
    A = pd.read_parquet("work/activities.parquet")
    add = W.scen.get("add_households", {})
    if add:
        rng = np.random.default_rng(99)
        hh_by_zone = per[per.gq == 0].groupby("zid").hid.unique()
        newp, newa = [], []
        nxt = int(max(per.pid.max(), 9_999_999)) + 20_000_000; nh = int(per.hid.max()) + 1
        hidx = per.groupby("hid").indices; aidx = A.groupby("pid").indices
        for z, n in add.items():
            pool = hh_by_zone.get(z)
            if pool is None or len(pool) == 0:
                continue
            for h in rng.choice(pool, size=int(n)):
                m = per.iloc[hidx[h]].copy()
                ids = np.arange(nxt, nxt + len(m)); nxt += len(m)
                rows = np.concatenate([aidx[p] for p in m.pid if p in aidx]) if len(m) else np.array([], int)
                a = A.iloc[rows].copy()
                a["pid"] = a.pid.map(dict(zip(m.pid, ids)))
                m["pid"] = ids; m["hid"] = nh; m["zid"] = z; nh += 1
                newp.append(m); newa.append(a)
        if newp:
            per = pd.concat([per] + newp, ignore_index=True); A = pd.concat([A] + newa, ignore_index=True)
    A = A[A.pid.isin(per.pid)]
    ic = pd.read_parquet("work/incommuters.parquet")
    n = len(ic)
    icp = pd.DataFrame({"pid": ic.pid.values, "zid": ic.hz.values, "ptype": 0, "AGEP": 40, "car": (RNG.random(n) < 0.9).astype(np.int8),
                        "incb": RNG.choice([1, 2], n).astype(np.int8), "driver": 1, "work_z": ic.wz.values, "school_z": -1, "hid": -1, "gq": 0})
    ica = pd.DataFrame({"pid": np.repeat(ic.pid.values, 3), "seq": np.tile([0, 1, 2], n), "act": np.tile([0, 1, 0], n).astype(np.int8),
                        "t_arr": np.c_[np.zeros(n), ic.t_arr - 0, ic.t_dep + 2700].ravel().astype(np.int32),
                        "t_dep": np.c_[ic.t_arr - 2700, ic.t_dep, np.full(n, 27 * 3600)].ravel().astype(np.int32)})
    per = pd.concat([per, icp], ignore_index=True)
    A = pd.concat([A, ica], ignore_index=True).sort_values(["pid", "seq"]).reset_index(drop=True)
    A = A[A.pid.isin(per.pid)].reset_index(drop=True)
    P = per.set_index("pid").loc[A.pid.unique()].reset_index()
    pidx = pd.Series(np.arange(len(P)), index=P.pid)
    A["pi"] = pidx.loc[A.pid].values.astype(np.int32)
    # fixed locations
    home = P.zid.values[A.pi]; work = P.work_z.values[A.pi]; sch = P.school_z.values[A.pi]
    loc = np.full(len(A), -1, np.int32)
    loc[A.act == 0] = home[A.act == 0]
    m = A.act == 1; loc[m] = np.where(work[m] >= 0, work[m], -1)
    m = A.act.isin([3, 4]); loc[m] = np.where(sch[m] >= 0, sch[m], -1)
    A["fixed"] = loc
    A["flex_act"] = np.where(A.fixed < 0, np.where(A.act.isin([1, 3, 4]), 2, A.act), -1).astype(np.int8)   # unassigned W/S/U -> like business
    off = np.r_[0, np.cumsum(A.groupby("pi", sort=True).size().values)].astype(np.int64)
    return P, A, off


@njit(parallel=True, cache=True)
def choose_destinations(off, act, fixed, t_dep, home, car, LS, lsize, lam, nC, seed):
    """Sequential destination choice for flexible activities: V = ln(size) + lam * [LS(prev->d) + LS(d->next anchor)] / 2 ... per person."""
    nP = off.shape[0] - 1
    loc = fixed.copy()
    for pi in prange(nP):
        np.random.seed(seed + pi)
        a0 = off[pi]; a1 = off[pi + 1]
        for i in range(a0 + 1, a1):
            if loc[i] >= 0:
                continue
            prev = loc[i - 1]
            nxt = -1
            for j in range(i + 1, a1):
                if fixed[j] >= 0:
                    nxt = fixed[j]; break
            if nxt < 0:
                nxt = home[pi]
            t = t_dep[i - 1]; h = t // 3600
            p = 0 if h < 6 else (1 if h < 9 else (2 if h < 15 else (3 if h < 19 else 4)))
            pu = act[i]; seg = car[pi]
            l = lam[pu]
            u = np.empty(nC, np.float64); mx = -1e30
            po = prev if prev < nC else -1; pn = nxt if nxt < nC else -1
            for d in range(nC):
                v = lsize[pu, d]
                if po >= 0:
                    v += l * LS[seg, p, po, d]
                else:
                    v += l * LS[seg, p, d, d] - 3.0
                if pn >= 0:
                    v += 0.5 * l * LS[seg, p, d, pn]
                u[d] = v
                if v > mx: mx = v
            s = 0.0
            for d in range(nC):
                u[d] = np.exp(u[d] - mx); s += u[d]
            r = np.random.random() * s; c = 0.0; ch = nC - 1
            for d in range(nC):
                c += u[d]
                if c >= r:
                    ch = d; break
            loc[i] = ch
    return loc


class Model:
    def __init__(self, scen, asc=None):
        self.W = World(scen)
        self.P, self.A, self.off = load_people(self.W)
        self.asc = asc if asc is not None else self.default_asc()
        self.rb = 0.15        # extra preference for rail in-vehicle time (calibrated to the bus/rail split)
        self.lam_scale = 1.0
        self.bus_mult = 1.0   # perceived bus in-vehicle time in route choice (calibrated)
        self.kappa_scale = 1.0
        # low-income fare: MBTA income-eligible 50% discount; base reflects partial enrolment
        self.lif = 1 - 0.5 * BASE_LIF_TAKEUP
        if "low_income_fare" in scen:
            self.lif = scen["low_income_fare"]
        if asc is None and os.path.exists("work/calib.npz"):
            c = np.load("work/calib.npz")
            self.asc = c["asc"]; self.rb = float(c["rb"]); self.lam_scale = float(c["lam_scale"])
            self.bus_mult = float(c["bus_mult"]) if "bus_mult" in c else 1.0
            self.kappa_scale = float(c["kappa_scale"]) if "kappa_scale" in c else 1.0
        self.W.mult = self.bus_mults()
        if os.path.exists("work/base/roads.npz") and scen.get("warm", True):
            r = np.load("work/base/roads.npz")
            if len(r["t17"]) == len(self.W.g["t0"]):
                self.W.edge_x = {h: r[f"x{h}"] for h in HOURS}
                # congested times recomputed with this scenario's capacities
                self.W.edge_t = {h: RN.bpr(self.W.g["t0"], r[f"x{h}"] + r[f"bg{h}"], self.W.cap) for h in HOURS}
        self.lam = np.zeros(10)
        for k, v in LAMBDA.items():
            self.lam[ACT[k]] = v

    @staticmethod
    def default_asc():
        # [purpose group (0 work, 1 school/univ, 2 other), mode, car in household]
        a = np.zeros((3, 8, 2))
        a[:, SR] = -1.5; a[:, WT] = -0.3; a[:, DT] = -1.5; a[:, BK] = -2.5; a[:, WK] = 0.3; a[:, TX] = -3.0; a[:, SB] = -99
        a[1, SB] = 0.5
        a[:, :, 0] += np.array([0, 0.5, 0.8, 0, 0.6, 0.6, 0.3, 0])   # households without a car lean to other modes
        return a

    # ----- leg utilities (vectorised over legs) -----
    def leg_utils(self, o, d, p, incb, car, dur_h, purp, tmin=None):
        W = self.W; n = len(o)
        bc = B_IVT * 60 / VOT[incb]          # utility per $
        V = np.full((8, n), -np.inf, np.float32)
        ct = W.car_t[p, o, d]; cd = W.car_d[o, d]
        park = np.where(purp == 1, 0.6 * W.park_day[d], np.minimum(W.park_day[d], W.park_day[d] / 8 * np.maximum(dur_h, 0.5)))
        toll = W.toll_od[p, o, d]
        cost_da = OPCOST * cd + park * 0.5 + toll           # parking counted half per leg (paid once per visit, both legs share)
        V[DA] = np.where(car == 1, B_IVT * ct + bc * cost_da, -np.inf)
        V[SR] = B_IVT * ct * 1.1 + bc * cost_da / OCC_SR
        tw = W.ts["WT"][p, o, d]
        fi = np.where(incb == 0, self.lif, 1.0)
        V[WT] = np.where(np.isnan(tw[:, 0]), -np.inf, B_IVT * tw[:, 0] + bc * tw[:, 1] * fi + B_IVT * self.rb * tw[:, 3])
        V[BK] = np.where(W.bike_d[np.minimum(o, W.nC - 1), d] < 15000, B_BIKE * W.bike_t[np.minimum(o, W.nC - 1), d], -np.inf)
        V[BK][o >= W.nC] = -np.inf
        wm = W.walk_m[o, d]
        V[WK] = np.where(wm < 5000, B_WALKMODE * wm / (4.8 / 3.6) / 60, -np.inf)
        V[TX] = B_IVT * (ct + 1.5 * 6) + bc * (TNC[0] + TNC[1] * cd + TNC[2] * ct + toll)
        V[SB] = B_IVT * ct * 1.6
        return np.nan_to_num(V, nan=-np.inf, neginf=-np.inf)

    def logsums(self, pg=2, incb=1):
        """Trip logsum matrices LS[car seg, period, o, d] over core zones, mid income, non-work constants."""
        W = self.W; nC = W.nC
        o, d = np.meshgrid(np.arange(nC), np.arange(nC), indexing="ij"); o = o.ravel(); d = d.ravel()
        LS = np.zeros((2, 5, nC, nC), np.float32)
        for p in range(5):
            for seg in (0, 1):
                V = self.leg_utils(o, d, np.full(len(o), p), np.full(len(o), incb), np.full(len(o), seg, np.int8), np.full(len(o), 8.0 if pg == 0 else 1.0),
                                   np.full(len(o), 1 if pg == 0 else 6))
                V[DT] = -np.inf; V[SB] = -np.inf
                V = V + self.asc[pg, :, seg][:, None]
                m = V.max(0)
                LS[seg, p] = (m + np.log(np.exp(V - m).sum(0))).reshape(nC, nC)
        return LS

    def run_choices(self, seed=1):
        W, A, P = self.W, self.A, self.P
        t = time.time()
        LS = self.logsums()
        home = P.zid.values.astype(np.int32)
        loc = choose_destinations(self.off, A.flex_act.where(A.flex_act >= 0, A.act).values.astype(np.int8), A.fixed.values.astype(np.int32),
                                  A.t_dep.values.astype(np.int32), home, P.car.values.astype(np.int8), LS, W.lsize, self.lam * self.lam_scale, W.nC, seed)
        A["loc"] = loc
        # legs: activity i-1 -> i
        nxt = np.r_[A.pi.values[1:] == A.pi.values[:-1], False]
        i1 = np.where(nxt)[0]; i2 = i1 + 1
        L = pd.DataFrame({"pi": A.pi.values[i2], "o": loc[i1], "d": loc[i2], "t_dep": A.t_dep.values[i1], "act_to": A.act.values[i2],
                          "act_from": A.act.values[i1], "dur_h": (A.t_dep.values[i2] - A.t_arr.values[i2]) / 3600})
        L["p"] = period_of(L.t_dep.values)
        # tours: a new tour starts at each departure from home
        L["tour"] = np.cumsum((L.act_from.values == 0) | np.r_[True, L.pi.values[1:] != L.pi.values[:-1]]) - 1
        hw = pd.Series(L.act_to.values == 1).groupby(L.tour.values).transform("max").values
        hs = pd.Series(np.isin(L.act_to.values, [3, 4])).groupby(L.tour.values).transform("max").values
        L["pg"] = np.where(hw, 0, np.where(hs, 1, 2))
        L["kschool"] = pd.Series(L.act_to.values == 3).groupby(L.tour.values).transform("max").values
        self.L = L
        self.choose_modes()
        print(f"  choices {time.time() - t:.0f}s: {len(L):,} trips, {L.tour.nunique():,} tours")

    def choose_modes(self):
        W, L, P = self.W, self.L, self.P
        pi = L.pi.values; o = L.o.values; d = L.d.values; p = L.p.values
        incb = P.incb.values[pi]; car = P.car.values[pi]; drv = P.driver.values[pi]
        V = self.leg_utils(o, d, p, incb, (car & drv).astype(np.int8), L.dur_h.values, L.act_to.values)
        V[SR] = np.where(True, V[SR], V[SR])
        # drive-to-transit: first leg from home uses DTo, last leg to home DTi, legs in between WT
        first = L.act_from.values == 0; last = L.act_to.values == 0
        dto = W.ts["DTo"][p, np.minimum(o, W.nC - 1), d]; dti = W.ts["DTi"][p, o, np.minimum(d, W.nC - 1)]
        bc = B_IVT * 60 / VOT[incb]
        fi = np.where(incb == 0, self.lif, 1.0)
        vdt = np.where(first, B_IVT * dto[:, 0] + bc * (dto[:, 1] * fi + DT_PARK / 2) + B_IVT * self.rb * dto[:, 3],
               np.where(last, B_IVT * dti[:, 0] + bc * (dti[:, 1] * fi + DT_PARK / 2) + B_IVT * self.rb * dti[:, 3], V[WT]))
        vdt = np.where((first & (o >= W.nC)) | (last & (d >= W.nC)), V[WT], vdt)      # external zones already drive to stations
        V[DT] = np.where((car & drv) == 1, np.nan_to_num(vdt, nan=-np.inf), -np.inf)
        V[SB] = np.where(L.kschool.values, V[SB], -np.inf)
        # tour sums
        tours = L.tour.values; starts = np.r_[0, np.where(np.diff(tours) != 0)[0] + 1]
        Vt = np.add.reduceat(np.where(np.isfinite(V), V, -1e6), starts, axis=1)
        pg = L.pg.values[starts]; seg = car[starts]
        Vt = Vt + self.asc[pg, :, seg].T
        # transit modes unavailable if any leg lacks a path; walking/biking tours limited by every leg
        Vt[Vt < -1e5] = -np.inf
        G = -np.log(-np.log(RNG.random(Vt.shape)))
        ch = np.argmax(Vt + G, axis=0)
        mx = Vt.max(0); pr = np.exp(Vt - mx); pr /= pr.sum(0)
        self.tour_prob = pr; self.tour_pg = pg; self.tour_seg = seg; self.tour_pi = pi[starts]
        L["mode"] = np.repeat(ch, np.diff(np.r_[starts, len(L)]))
        # drive-to-transit legs in the middle of the tour are walk-transit legs
        L["tmode"] = np.where((L["mode"] == DT) & ~(first | last), WT, L["mode"])

    # ----- assignment -----
    def assign_roads(self, iters=4):
        W, L = self.W, self.L; g = W.g
        veh = np.select([L.tmode == DA, L.tmode == SR, L.tmode == TX], [1.0, 1 / OCC_SR, 1.4], 0.0)
        hours = np.minimum(L.t_dep.values // 3600, 26)
        df = pd.DataFrame({"h": hours, "o": L.o.values, "d": L.d.values, "v": veh})
        df = df[df.v > 0].groupby(["h", "o", "d"]).v.sum().reset_index()
        cap = W.cap; t0 = g["t0"]
        # background: share of capacity with the base run's hourly profile; in scenarios it responds on each
        # edge in proportion to the change of modelled traffic on that edge (dampened by RESP)
        if os.path.exists("work/base/bg_profile.npy") and self.W.scen.get("spec") is not None:
            prof = pd.Series(np.load("work/base/bg_profile.npy"))
        else:
            prof = df.groupby("h").v.sum().reindex(range(27)).fillna(0); prof = prof / prof.loc[6:19].max()
            self.bg_profile = prof.values
        kap = np.array([W.kappa.get(c, 0.0) for c in W.edge_cls]) * self.kappa_scale
        if self.W.scen.get("spec") is not None and os.path.exists("work/base/roads.npz") and hasattr(self, "_xprev"):
            b = np.load("work/base/roads.npz")
            xb = sum(b[f"x{h}"] for h in HOURS); xs = self._xprev
            r = np.clip(np.where(xb > 50, xs / np.maximum(xb, 1e-6), 1.0), 0.5, 1.5)
            resp = np.array([RESP.get(c, 0.7) for c in W.edge_cls])
            kap = kap * (1 + resp * (r - 1))
        self.veh_hour = {}
        for h in HOURS:
            dh = df[df.h == h]
            dem = np.zeros((W.nZ, W.nZ)); dem[dh.o.values, dh.d.values] = dh.v.values
            bg = kap * np.where(np.isfinite(cap) & (cap < 1e8), cap, 0) * prof.loc[h]
            x = W.edge_x[h]; t = W.edge_t[h]
            k0 = getattr(self, "_msa_k", 0)      # MSA step counter carried across model iterations
            for it in range(iters):
                T, D, y = RN.skim_and_load(np.arange(W.nZ, dtype=np.int32), g["off"], g["u"], g["v"], t, g["len"], g["nN"], W.nZ, dem, 15)
                x = y if (it == 0 and not x.any()) else x + (y - x) / (k0 + it + 2)
                t = RN.bpr(t0, x + bg, cap)
            W.edge_x[h] = x; W.edge_t[h] = t; W.edge_bg = getattr(W, "edge_bg", {}); W.edge_bg[h] = bg
            self.veh_hour[h] = float(dem.sum())
        self._msa_k = getattr(self, "_msa_k", 0) + iters
        self._xprev = sum(W.edge_x[h] for h in HOURS)

    def assign_transit(self, record=True):
        W, L = self.W, self.L; z = W.tz
        assert len(W.mult) == len(W.RT) == len(W.R_type), "per-route arrays out of step with the timetable"
        tl = L[L.tmode.isin([WT, DT])]
        kinds = {"WT": (tl[(tl.tmode == WT) | ~((tl.act_from == 0) | (tl.act_to == 0)) | ((tl.tmode == DT) & (((tl.act_from == 0) & (tl.o >= W.nC)) | ((tl.act_to == 0) & (tl.d >= W.nC))))], W.acc, W.acc),
                 "DTo": (tl[(tl.tmode == DT) & (tl.act_from == 0) & (tl.o < W.nC)], W.dacc, W.acc),
                 "DTi": (tl[(tl.tmode == DT) & (tl.act_to == 0) & (tl.act_from != 0) & (tl.d < W.nC)], W.acc, W.dacc)}
        loads = np.zeros(z["T_arr"].shape[0], np.float64); outs = []; boards = np.zeros(len(W.RT) + z["nS"])
        for k, (d, a, e) in kinds.items():
            if not len(d):
                continue
            d = d.assign(tb=(d.t_dep.values // 120) * 120).sort_values(["o", "tb", "d"])
            grp = d.groupby(["o", "tb"]).size()
            o_list = grp.index.get_level_values(0).values.astype(np.int32); t_list = grp.index.get_level_values(1).values.astype(np.int32)
            d_off = np.r_[0, np.cumsum(grp.values)].astype(np.int64)
            ld, rows, bd = R.assign(o_list, t_list, d_off, d.d.values.astype(np.int32), np.ones(len(d), np.float32), a[0], a[1], a[2], e[0], e[1], e[2],
                                z["R_stops"], z["R_off"], z["R_trip_off"], z["R_data_off"], z["T_arr"], z["T_dep"], z["SR_off"], z["SR"],
                                z["FP_off"], z["FP_to"], z["FP_t"], z["nS"], z["R_fare"], z["R_bit"], W.R_type, z["S_crz"], W.mult, 3 * 3600, 15)
            loads += ld.sum(0); boards += bd
            outs.append(pd.DataFrame(rows, columns=R.FIELDS, index=d.index))
        self.seg_load = loads; self.route_board = boards[:len(W.RT)]; self.stop_board = boards[len(W.RT):]
        self.tleg = pd.concat(outs) if outs else pd.DataFrame(columns=R.FIELDS)

    def bus_mults(self):
        """Route-choice perception of bus in-vehicle time; fare-free routes are exempt because route choice
        ignores fares and a $1.70 saving is worth ~6-8 min to the riders of those routes."""
        # only routes that are fare-free today (23/28/29, network local_bus_free): the exemption is part of the calibration,
        # so making more routes free in a scenario must not also make them look faster
        free = (self.W.tz["R_fare"][:len(self.W.R_type)] == 6) & self.W.RT.gtfs_route.isin(BASE_FREE_ROUTES).values
        m = np.where(self.W.R_type == 3, self.bus_mult, 1.0)
        return np.where(free, 1.0, m)

    def congestion_index(self, hour=17, towns=("Boston", "Cambridge", "Somerville", "Brookline")):
        """VKT-weighted congested/free-flow time ratio on modelled roads in the given towns (TomTom-style)."""
        W = self.W; g = W.g
        if not hasattr(W, "edge_town"):
            from scipy.spatial import cKDTree
            N = pd.read_parquet("work/road_nodes.parquet")
            _, i = cKDTree(np.c_[W.zc.x, W.zc.y]).query(N[["x", "y"]].values)
            nt = W.zc.town.values[i]
            W.edge_town = np.where(g["eid"] >= 0, nt[np.minimum(g["u"], len(nt) - 1)], "")
        m = np.isin(W.edge_town, towns) & (g["eid"] >= 0)
        x = W.edge_x[hour] + W.edge_bg[hour]
        vkt = x[m] * g["len"][m]
        return float(np.sum(vkt * W.edge_t[hour][m] / g["t0"][m]) / np.sum(vkt))

    def leg_times(self):
        """Door-to-door minutes for each leg in its chosen mode."""
        W, L = self.W, self.L
        o, d, p, m = L.o.values, L.d.values, L.p.values, L.tmode.values
        tt = W.car_t[p, o, d].astype(np.float64)
        tt = np.where(m == TX, tt + 6, tt)
        tt = np.where(m == WK, W.walk_m[o, d] / (4.8 / 3.6) / 60, tt)
        tt = np.where(m == BK, W.bike_t[np.minimum(o, W.nC - 1), d] / 1.0, tt)
        if hasattr(self, "tleg") and len(self.tleg):
            tr = pd.Series(np.nan, index=L.index); tr.loc[self.tleg.index] = self.tleg.time.values / 60
            tt = np.where(np.isin(m, [WT, DT]), tr.values, tt)
        return tt

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        W = self.W
        self.L["tt"] = self.leg_times().astype(np.float32)
        self.L.to_parquet(f"{d}/legs.parquet")
        np.savez_compressed(f"{d}/roads.npz", **{f"x{h}": W.edge_x[h] for h in HOURS}, **{f"t{h}": W.edge_t[h] for h in HOURS},
                            **{f"bg{h}": W.edge_bg[h] for h in HOURS})
        if hasattr(self, "bg_profile"):
            np.save(f"{d}/bg_profile.npy", self.bg_profile)
        np.savez_compressed(f"{d}/transit.npz", seg_load=self.seg_load, route_board=self.route_board, stop_board=self.stop_board)
        if hasattr(self, "tleg"):
            self.tleg.to_parquet(f"{d}/transit_legs.parquet")
        self.P[["pid", "zid", "ptype", "car", "incb", "hid", "work_z"]].to_parquet(f"{d}/people.parquet")

    # ----- results -----
    def boardings(self):
        """Boardings by route (sum over trips of riders boarding): segment-load increases."""
        return pd.Series(self.route_board, index=self.W.RT.index)

    def summary(self):
        L, W = self.L, self.W
        P = self.P
        res = {}
        L["res"] = P.hid.values[L.pi.values] >= 0
        res["trips"] = int(len(L))
        res["mode_share"] = (L.tmode.map(dict(enumerate(MODES))).value_counts(normalize=True).round(4)).to_dict()
        return res


def boardings_by_line(M):
    b = M.boardings(); RT = M.W.RT
    line = np.select([RT.gtfs_route.str.startswith("Red"), RT.gtfs_route.isin(["Orange"]), RT.gtfs_route.isin(["Blue"]),
                      RT.gtfs_route.str.startswith("Green"), RT.gtfs_route.isin(["Mattapan"]), RT.type == 2, RT.type == 4,
                      RT.gtfs_route.isin(["741", "742", "743", "746", "749", "751"])],
                     ["Red", "Orange", "Blue", "Green", "Mattapan", "Commuter Rail", "Ferry", "Silver Line"], "Bus")
    return b.groupby(line).sum()


OBS = {"Red": 182783, "Orange": 172719, "Blue": 57891, "Green": 134581, "Mattapan": 3082, "Silver Line": 40268, "Bus": 346493, "Commuter Rail": 113956}


def acs_targets(M):
    """ACS 2020-24 commute mode shares (excl. WFH) for Inner Core residents, by town."""
    b = pd.read_csv("raw/t/acs/b08301.dat", sep="|", dtype={"GEO_ID": str}); b["GEOID"] = b.GEO_ID.str[-12:]
    z = M.W.zc[["zid", "GEOID", "town"]].merge(b, on="GEOID")
    t = pd.DataFrame({"town": z.town, "DA": z.B08301_E003, "SR": z.B08301_E004, "PT": z.B08301_E010, "BK": z.B08301_E018, "WK": z.B08301_E019,
                      "OT": z.B08301_E016 + z.B08301_E017 + z.B08301_E020})
    return t.groupby("town").sum()


def model_commute_shares(M):
    L = M.L; P = M.P
    w = L[(L.act_to == 1) & (P.hid.values[L.pi.values] >= 0)].drop_duplicates("pi")
    town = M.W.zc.town.values[P.zid.values[w.pi.values]]
    m = w.tmode.map({DA: "DA", SR: "SR", WT: "PT", DT: "PT", BK: "BK", WK: "WK", TX: "OT", SB: "SR"})
    return pd.crosstab(town, m)


def run(scen_name, n_iter=5, calibrate=False, asc=None, out=None):
    scen = {} if scen_name == "base" else json.load(open(scen_name))
    t0 = time.time()
    M = Model(scen, asc)
    print(f"setup {time.time() - t0:.0f}s: {len(M.P):,} people, {len(M.A):,} activities")
    W = M.W
    for it in range(n_iter):
        t = time.time()
        W.car_skims(); W.transit_skims()
        M.run_choices(seed=100 + it)
        M.assign_roads()
        M.assign_transit()
        bl = boardings_by_line(M)
        msg = " ".join(f"{k} {bl.get(k, 0)/1000:.0f}k/{v/1000:.0f}k" for k, v in OBS.items())
        print(f"iter {it} {time.time() - t:.0f}s | boardings model/observed: {msg}")
        if calibrate:
            calibrate_step(M, bl, it)
    return M


# Non-work and school trip mode shares: NHTS 2017, Boston CBSA households in urban / second-city block groups
NHTS_OTHER = {"DA": 0.432, "SR": 0.168, "BK": 0.016, "WK": 0.281, "TX": 0.010}
NHTS_SCHOOL = {"SR": 0.30, "SB": 0.20, "BK": 0.03, "WK": 0.27}
CONG_TARGET = 1.84                  # TomTom Traffic Index 2025, Boston: rush-hour congestion level 84%
NONWORK_KM = 3.44 * 1.609            # mean trip length (NHTS 2017, same households, trips < 40 mi)
BUS_SHARE = (346493 + 40268) / (346493 + 40268 + 182783 + 172719 + 57891 + 134581 + 3082)


def calibrate_step(M, bl, it, damp=0.8):
    """Adjust constants: work tours to ACS commute shares (region), school and other tours to NHTS
    urban-Boston shares (relative to car), transit level to MBTA boardings, rail preference to the
    bus/rail split, destination-choice distance sensitivity to NHTS trip length."""
    L, P = M.L, M.P
    t = acs_targets(M).sum(); t = t / t.sum()
    m = model_commute_shares(M).sum(); m = m / m.sum()
    for k, md in {"SR": [SR], "PT": [WT, DT], "BK": [BK], "WK": [WK], "OT": [TX]}.items():
        adj = np.log(max(t[k], 1e-4) / max(m.get(k, 0), 1e-4)) - np.log(max(t["DA"], 1e-4) / max(m.get("DA", 0), 1e-4))
        M.asc[0, md, :] += damp * adj
    res = P.hid.values[L.pi.values] >= 0
    for pg, tg, base in ((2, NHTS_OTHER, "DA"), (1, NHTS_SCHOOL, "SR")):
        sel = res & (L.pg.values == pg)
        ms = pd.Series(L.tmode.values[sel]).map(dict(enumerate(MODES))).value_counts(normalize=True)
        tot = sum(tg.values())
        for k, v in tg.items():
            if k == base:
                continue
            adj = np.log(v / tot / max(ms.get(k, 0), 1e-4)) - np.log(tg[base] / tot / max(ms.get(base, 0), 1e-4))
            M.asc[pg, MODES.index(k), :] += damp * adj
        print(f"   pg{pg} model shares", ms.round(3).to_dict())
    tot_obs = sum(OBS.values()) * 0.9      # ~10% of riders: visitors, airport, and trips by people living outside the Inner Core that stay outside it
    M.asc[1:, [WT, DT], :] += damp * np.log(tot_obs / max(bl.sum(), 1))
    bus = bl.get("Bus", 0) + bl.get("Silver Line", 0); rt = sum(bl.get(k, 0) for k in ["Red", "Orange", "Blue", "Green", "Mattapan"])
    share = bus / max(bus + rt, 1)
    M.rb += damp * 0.5 * (share - BUS_SHARE) / max(BUS_SHARE * (1 - BUS_SHARE), 1e-3) * 0.1
    nw = res & (L.pg.values == 2) & (L.o.values != L.d.values) | (res & (L.pg.values == 2))
    km = float(np.mean(M.W.walk_m[L.o.values[nw], L.d.values[nw]])) / 1000
    M.lam_scale *= (km / NONWORK_KM) ** damp
    M.bus_mult = float(np.clip(M.bus_mult * (share / BUS_SHARE) ** 1.5, 0.8, 2.0))
    M.W.mult = M.bus_mults()
    ci = M.congestion_index()
    M.kappa_scale *= ((CONG_TARGET - 1) / max(ci - 1, 0.05)) ** 0.35
    print(f"   PM-peak congestion index {ci:.2f} (TomTom 2025 rush-hour level 84% -> {CONG_TARGET}); kappa x{M.kappa_scale:.2f}; bus perception x{M.bus_mult:.2f}")
    print(f"   work target {t.round(3).to_dict()}\n   work model  {m.round(3).to_dict()}")
    print(f"   transit boardings {bl.sum():,.0f} (target {tot_obs:,.0f}); bus share {share:.3f} (obs {BUS_SHARE:.3f}) rb={M.rb:.3f}; non-work km {km:.2f} (target {NONWORK_KM:.2f}) lam x{M.lam_scale:.2f}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "base"
    M = run(name, n_iter=int(sys.argv[2]) if len(sys.argv) > 2 else 3, calibrate=(name == "base"))
    if name == "base":
        np.savez("work/calib.npz", asc=M.asc, rb=M.rb, lam_scale=M.lam_scale, bus_mult=M.bus_mult, kappa_scale=M.kappa_scale)
        M.save("work/base")
