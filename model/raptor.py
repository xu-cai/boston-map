"""RAPTOR transit router (numba), zone-to-zone skims and path loading.

Rounds k = number of vehicles boarded. For each origin zone and departure time it finds, for every
destination zone, the path that minimises arrival time + transfer penalty, then walks the path back to
split it into in-vehicle, wait and walk time, count transfers, record the modes used and the fare,
and (for assignment) add the trip's passengers to every vehicle segment it rides.
"""
import numpy as np, pandas as pd
from numba import njit, prange
from scipy.spatial import cKDTree

INF = np.int32(2**30)
K = 5                    # up to 5 vehicles (4 transfers)
XPEN = 300               # 5-minute penalty per extra boarding when choosing among rounds
WALK = 1.25              # m/s
FIELDS = ["time", "ivt", "wait", "walk", "nxfer", "fare", "modes", "ivt_rail", "wait1"]
NF = len(FIELDS)


def load(path="work/raptor.npz", routes="work/routes.parquet", stops="work/stops.parquet"):
    z = dict(np.load(path))
    n = np.diff(z["R_off"]); nt = np.diff(z["R_trip_off"])
    z["R_data_off"] = np.concatenate([[0], np.cumsum(n * nt)]).astype(np.int64)
    RT = pd.read_parquet(routes); S = pd.read_parquet(stops)
    z["nS"] = len(S)
    # per-route fare class: 0 local bus, 1 subway/LR/SL-Waterfront, 2 commuter rail, 3 ferry, 4 express bus
    fc = RT.fare_class.fillna("").values
    net = RT.gtfs_route.map(pd.read_csv("raw/t/gtfs/routes.txt", dtype=str).set_index("route_id").network_id).fillna("").values
    z["R_fare"] = np.select([net == "local_bus_free", fc == "Commuter Rail", RT.type.values == 4, fc == "Inner Express", fc == "Outer Express",
                             fc == "Rapid Transit"], [6, 2, 3, 4, 5, 1], 0).astype(np.int8)   # 6 = fare-free (routes 23, 28, 29)
    # mode bit: 1 bus, 2 subway/LR, 4 commuter rail, 8 ferry
    t = RT.type.values
    z["R_bit"] = np.select([t == 3, (t == 0) | (t == 1), t == 2, t == 4], [1, 2, 4, 8], 1).astype(np.int8)
    zid = S.zone_id.fillna("").str.extract(r"CR-zone-(\w+)")[0].fillna("")
    z["S_crz"] = np.array([0 if v == "1A" else (int(v) if v.isdigit() else -1) for v in zid], np.int8)
    return z


def access_lists(zx, zy, S, radius=1000.0, drive_only=None, drive_radius=8000.0, drive_types=None):
    """CSR lists zone -> (stop, seconds). Walk access within radius (1.3x crow-fly);
    zones flagged drive_only use drive access (25 km/h, +5 min parking) to rail/ferry stops."""
    xy = S[["x", "y"]].values; tree = cKDTree(xy)
    off = [0]; st = []; tt = []
    for i in range(len(zx)):
        if drive_only is not None and drive_only[i]:
            idx = tree.query_ball_point([zx[i], zy[i]], drive_radius)
            idx = [j for j in idx if drive_types[j]]
            d = np.hypot(xy[idx, 0] - zx[i], xy[idx, 1] - zy[i]) * 1.3
            t = d / (25 / 3.6) + 300
        else:
            idx = tree.query_ball_point([zx[i], zy[i]], radius)
            d = np.hypot(xy[idx, 0] - zx[i], xy[idx, 1] - zy[i]) * 1.3
            t = d / WALK + 60
        st.extend(idx); tt.extend(t.astype(np.int32)); off.append(len(st))
    return np.array(off, np.int32), np.array(st, np.int32), np.array(tt, np.int32)


@njit(cache=True)
def _earliest_trip(T_dep, base, ns, nt, i, t):
    lo, hi = 0, nt
    while lo < hi:
        m = (lo + hi) // 2
        if T_dep[base + m * ns + i] < t:
            lo = m + 1
        else:
            hi = m
    return lo


@njit(cache=True)
def _raptor(t0, a_st, a_t, R_stops, R_off, R_trip_off, R_data_off, T_arr, T_dep, SR_off, SR, FP_off, FP_to, FP_t,
            nS, tmax, ivt_mult, tau, best, Lk, La, Lb, Lr):
    """tau[k,s]: earliest arrival at s with k vehicles. Labels: Lk kind (0 access, 1 ride, 2 walk),
    La trip-index-in-route (ride) / previous stop (walk), Lb board position (ride), Lr route (ride).
    ivt_mult[r] scales a route's in-vehicle time (crowding feedback); 1.0 = timetable."""
    nR = R_off.shape[0] - 1
    tau[:] = INF; best[:] = INF; Lk[:] = -1
    marked = np.zeros(nS, np.bool_)
    for j in range(a_st.shape[0]):
        s = a_st[j]; t = t0 + a_t[j]
        if t < tau[0, s]:
            tau[0, s] = t; best[s] = t; Lk[0, s] = 0; marked[s] = True
    qpos = np.full(nR, -1, np.int32)
    for k in range(1, tau.shape[0]):
        qpos[:] = -1
        any_m = False
        for s in range(nS):
            if marked[s]:
                any_m = True
                for q in range(SR_off[s], SR_off[s + 1]):
                    r = SR[q, 0]; p = SR[q, 1]
                    if qpos[r] == -1 or p < qpos[r]:
                        qpos[r] = p
                marked[s] = False
        if not any_m:
            break
        newm = np.zeros(nS, np.bool_)
        for r in range(nR):
            p0 = qpos[r]
            if p0 < 0:
                continue
            ns = R_off[r + 1] - R_off[r]; nt = R_trip_off[r + 1] - R_trip_off[r]; base = R_data_off[r]
            et = -1; bp = -1; tb = 0
            for i in range(p0, ns):
                s = R_stops[R_off[r] + i]
                if et >= 0:
                    a = T_arr[base + et * ns + i]
                    if ivt_mult[r] != 1.0:
                        a = tb + np.int32((a - tb) * ivt_mult[r])
                    if a < best[s] and a < tmax:
                        tau[k, s] = a; best[s] = a; Lk[k, s] = 1; La[k, s] = et; Lb[k, s] = bp; Lr[k, s] = r
                        newm[s] = True
                pt = tau[k - 1, s]
                if pt < INF and (et < 0 or pt <= T_dep[base + et * ns + i]):
                    j = _earliest_trip(T_dep, base, ns, nt, i, pt)
                    if j < nt and (et < 0 or j < et):
                        et = j; bp = i; tb = T_dep[base + j * ns + i]
        # footpaths from stops reached by vehicle in this round
        for s in range(nS):
            if newm[s] and Lk[k, s] == 1:
                for q in range(FP_off[s], FP_off[s + 1]):
                    u = FP_to[q]; a = tau[k, s] + FP_t[q]
                    if a < best[u] and a < tmax:
                        tau[k, u] = a; best[u] = a; Lk[k, u] = 2; La[k, u] = s; marked[u] = True
        for s in range(nS):
            if newm[s]:
                marked[s] = True


@njit(cache=True)
def _backtrack(k, s, t0, tau, Lk, La, Lb, Lr, R_stops, R_off, R_data_off, T_dep, T_arr, R_fare, R_bit, R_type, S_crz, out,
               load, w, R_trip_off, seg_load, board):
    """Walk the path back from (k, s); fill out[ivt, wait, walk, nxfer, fare, modes, ivt_rail, wait1].
    If load, add weight w to the boarded segments (seg_load indexed like T_arr)."""
    ivt = 0.0; wait = 0.0; walk = 0.0; modes = 0; rides = 0; ivr = 0.0
    fare_bus = False; fare_sub = False; crmax = -2; ferry = False; exp = 0; wait1 = 0.0
    while k > 0:
        kind = Lk[k, s]
        if kind == 2:
            p = La[k, s]; walk += tau[k, s] - tau[k, p]; s = p; continue
        r = Lr[k, s]; j = La[k, s]; bp = Lb[k, s]
        ns = R_off[r + 1] - R_off[r]; base = R_data_off[r]
        ap = -1
        for i in range(bp + 1, ns):
            if R_stops[R_off[r] + i] == s:
                ap = i; break
        dep = T_dep[base + j * ns + bp]; arr = tau[k, s]
        ivt += arr - dep
        if R_type[r] <= 2:
            ivr += arr - dep
        bs = R_stops[R_off[r] + bp]
        wt = dep - tau[k - 1, bs]
        wait += wt; wait1 = wt
        modes |= R_bit[r]; rides += 1
        fc = R_fare[r]
        if fc == 0: fare_bus = True
        elif fc == 1: fare_sub = True
        elif fc == 2:
            z1 = S_crz[bs]; z2 = S_crz[s]
            crmax = max(crmax, max(z1, z2))
        elif fc == 3: ferry = True
        elif fc == 4 or fc == 5: exp = max(exp, fc)
        if load:
            board[r] += w
            board[R_off.shape[0] - 1 + bs] += w
            for i in range(bp, ap):
                seg_load[base + j * ns + i] += w
        s = bs; k -= 1
    # access walk
    walk += tau[0, s] - t0
    fare = 0.0
    if crmax >= -1:
        fare = 2.40 if crmax <= 0 else (6.50, 7.00, 8.00, 8.75, 9.75, 10.50, 11.00, 12.25, 12.75, 13.25)[min(crmax, 10) - 1]
    elif ferry:
        fare = 6.50
    elif exp == 5:
        fare = 7.00
    elif exp == 4:
        fare = 4.25
    elif fare_sub:
        fare = 2.40
    elif fare_bus:
        fare = 1.70
    out[1] = ivt; out[2] = wait; out[3] = walk; out[4] = max(rides - 1, 0); out[5] = fare; out[6] = modes
    out[7] = ivr; out[8] = wait1


@njit(cache=True)
def _egress_best(tau, e_off, e_st, e_t, d):
    bk = -1; bs = -1; bv = INF; ba = INF
    for q in range(e_off[d], e_off[d + 1]):
        s = e_st[q]
        for k in range(1, tau.shape[0]):
            a = tau[k, s]
            if a < INF:
                v = a + e_t[q] + XPEN * (k - 1)
                if v < bv:
                    bv = v; bk = k; bs = s; ba = a + e_t[q]
    return bk, bs, ba


@njit(parallel=True, cache=True)
def skim(origins, t0s, a_off, a_st, a_t, e_off, e_st, e_t, nZ, R_stops, R_off, R_trip_off, R_data_off, T_arr, T_dep,
         SR_off, SR, FP_off, FP_to, FP_t, nS, R_fare, R_bit, R_type, S_crz, ivt_mult, horizon):
    """Average skims over departure times t0s. Returns [nO, nZ, NF]; unreachable -> time = inf."""
    nO = origins.shape[0]
    res = np.zeros((nO, nZ, 9), np.float32)
    cnt = np.zeros((nO, nZ), np.int32)
    dummy = np.zeros(1, np.float32); dummyb = np.zeros(1, np.float64)
    for oi in prange(nO):
        o = origins[oi]
        tau = np.empty((K + 1, nS), np.int32); best = np.empty(nS, np.int32)
        Lk = np.empty((K + 1, nS), np.int8); La = np.empty((K + 1, nS), np.int32)
        Lb = np.empty((K + 1, nS), np.int32); Lr = np.empty((K + 1, nS), np.int32)
        out = np.zeros(9, np.float64)
        for t0 in t0s:
            _raptor(t0, a_st[a_off[o]:a_off[o + 1]], a_t[a_off[o]:a_off[o + 1]], R_stops, R_off, R_trip_off, R_data_off,
                    T_arr, T_dep, SR_off, SR, FP_off, FP_to, FP_t, nS, t0 + horizon, ivt_mult, tau, best, Lk, La, Lb, Lr)
            for d in range(nZ):
                if d == o:
                    continue
                bk, bs, ba = _egress_best(tau, e_off, e_st, e_t, d)
                if bk < 0:
                    continue
                _backtrack(bk, bs, t0, tau, Lk, La, Lb, Lr, R_stops, R_off, R_data_off, T_dep, T_arr, R_fare, R_bit, R_type,
                           S_crz, out, False, 0.0, R_trip_off, dummy, dummyb)
                res[oi, d, 0] += ba - t0
                for f in range(1, 9):
                    if f == 3:
                        res[oi, d, 3] += out[3] + (ba - tau[bk, bs])
                    elif f == 6:
                        res[oi, d, 6] = np.float32(int(res[oi, d, 6]) | int(out[6]))
                    else:
                        res[oi, d, f] += out[f]
                cnt[oi, d] += 1
    for oi in range(nO):
        for d in range(nZ):
            c = cnt[oi, d]
            if c == 0:
                res[oi, d, 0] = np.inf
            else:
                for f in range(9):
                    if f != 6:
                        res[oi, d, f] /= c
    return res, cnt


@njit(parallel=True, cache=True)
def assign(o_list, t_list, d_off, d_zone, d_w, a_off, a_st, a_t, e_off, e_st, e_t, R_stops, R_off, R_trip_off, R_data_off,
           T_arr, T_dep, SR_off, SR, FP_off, FP_to, FP_t, nS, R_fare, R_bit, R_type, S_crz, ivt_mult, horizon, nthreads):
    """For each (origin zone, departure second) group, route passengers to their destination zones and
    load vehicle segments. Returns per-thread segment loads (summed by caller) and per-trip results
    [time, ivt, wait, walk, nxfer, fare, modes, ivt_rail, wait1] for each destination row."""
    nG = o_list.shape[0]
    loads = np.zeros((nthreads, T_arr.shape[0]), np.float32)
    boards = np.zeros((nthreads, R_off.shape[0] - 1 + nS), np.float64)
    outrows = np.full((d_zone.shape[0], 9), np.nan, np.float32)
    chunk = (nG + nthreads - 1) // nthreads
    for th in prange(nthreads):
        tau = np.empty((K + 1, nS), np.int32); best = np.empty(nS, np.int32)
        Lk = np.empty((K + 1, nS), np.int8); La = np.empty((K + 1, nS), np.int32)
        Lb = np.empty((K + 1, nS), np.int32); Lr = np.empty((K + 1, nS), np.int32)
        out = np.zeros(9, np.float64)
        for g in range(th * chunk, min(nG, (th + 1) * chunk)):
            o = o_list[g]; t0 = t_list[g]
            _raptor(t0, a_st[a_off[o]:a_off[o + 1]], a_t[a_off[o]:a_off[o + 1]], R_stops, R_off, R_trip_off, R_data_off,
                    T_arr, T_dep, SR_off, SR, FP_off, FP_to, FP_t, nS, t0 + horizon, ivt_mult, tau, best, Lk, La, Lb, Lr)
            for q in range(d_off[g], d_off[g + 1]):
                d = d_zone[q]
                bk, bs, ba = _egress_best(tau, e_off, e_st, e_t, d)
                if bk < 0:
                    continue
                _backtrack(bk, bs, t0, tau, Lk, La, Lb, Lr, R_stops, R_off, R_data_off, T_dep, T_arr, R_fare, R_bit, R_type,
                           S_crz, out, True, d_w[q], R_trip_off, loads[th], boards[th])
                outrows[q, 0] = ba - t0
                for f in range(1, 9):
                    outrows[q, f] = out[f]
                outrows[q, 3] += ba - tau[bk, bs]
    return loads, outrows, boards.sum(axis=0)
