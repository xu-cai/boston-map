"""Road skims and traffic assignment (numba).

Zones are virtual nodes attached by connectors. One-to-all Dijkstra per origin zone (binary heap),
all-or-nothing loading along the shortest-path tree, Frank-Wolfe-style MSA iterations with BPR delays.
"""
import numpy as np, pandas as pd
from numba import njit, prange

ALPHA, BETA = 0.15, 4.0


def build():
    N = pd.read_parquet("work/road_nodes.parquet"); E = pd.read_parquet("work/road_edges.parquet"); C = pd.read_parquet("work/connectors.parquet")
    nN = len(N); zmax = int(C.zid.max()) + 1
    # graph nodes: road nodes 0..nN-1, then zone nodes nN..nN+nZ-1; connector edges are never loaded with capacity
    u = np.r_[E.u.values, nN + C.zid.values, C.nid.values]
    v = np.r_[E.v.values, C.nid.values, nN + C.zid.values]
    t0 = np.r_[E.t0.values, C.t.values, C.t.values]
    cap = np.r_[E.cap.values, np.full(2 * len(C), 1e9)]
    length = np.r_[E.len.values, C.dist.values * 1.3, C.dist.values * 1.3]
    o = np.argsort(u, kind="stable")
    g = dict(u=u[o].astype(np.int32), v=v[o].astype(np.int32), t0=t0[o], cap=cap[o], len=length[o],
             eid=np.r_[E.eid.values, np.full(2 * len(C), -1)][o].astype(np.int32))
    g["off"] = np.searchsorted(g["u"], np.arange(nN + zmax + 1)).astype(np.int32)
    g["nN"] = nN; g["nZ"] = zmax
    # zone nodes may only be passed through as origin/destination: block transit through zone nodes
    return g, E


@njit(cache=True)
def _dijkstra(src, off, v, w, nV, nN, dist, pred):
    dist[:] = np.inf; pred[:] = -1
    hk = np.empty(v.shape[0] + 8, np.float64); hv = np.empty(v.shape[0] + 8, np.int32); n = 0
    dist[src] = 0.0; hk[0] = 0.0; hv[0] = src; n = 1
    while n > 0:
        d = hk[0]; x = hv[0]
        n -= 1; hk[0] = hk[n]; hv[0] = hv[n]
        i = 0
        while True:
            l = 2 * i + 1; r = l + 1; m = i
            if l < n and hk[l] < hk[m]: m = l
            if r < n and hk[r] < hk[m]: m = r
            if m == i: break
            hk[i], hk[m] = hk[m], hk[i]; hv[i], hv[m] = hv[m], hv[i]; i = m
        if d > dist[x]:
            continue
        if x >= nN and x != src:
            continue   # do not route through other zones
        for q in range(off[x], off[x + 1]):
            y = v[q]; nd = d + w[q]
            if nd < dist[y]:
                dist[y] = nd; pred[y] = q
                j = n; hk[n] = nd; hv[n] = y; n += 1
                while j > 0:
                    p = (j - 1) // 2
                    if hk[p] <= hk[j]: break
                    hk[p], hk[j] = hk[j], hk[p]; hv[p], hv[j] = hv[j], hv[p]; j = p
    return dist


@njit(parallel=True, cache=True)
def skim_and_load(origins, off, u, v, w, length, nN, nZ, demand, nthreads):
    """For every origin zone: shortest paths to all zones (time, distance), and if demand is given
    (nO x nZ), all-or-nothing load onto edges. Returns time[nO,nZ], dist[nO,nZ], edge flows."""
    nV = off.shape[0] - 1; nO = origins.shape[0]
    T = np.full((nO, nZ), np.inf, np.float32); D = np.full((nO, nZ), np.inf, np.float32)
    flows = np.zeros((nthreads, v.shape[0]), np.float64)
    chunk = (nO + nthreads - 1) // nthreads
    for th in prange(nthreads):
        dist = np.empty(nV, np.float64); pred = np.empty(nV, np.int32); acc = np.zeros(nV, np.float64)
        for oi in range(th * chunk, min(nO, (th + 1) * chunk)):
            src = nN + origins[oi]
            _dijkstra(src, off, v, w, nV, nN, dist, pred)
            for z in range(nZ):
                y = nN + z
                if dist[y] < np.inf:
                    T[oi, z] = dist[y]
                    # distance along the tree
                    L = 0.0; x = y; dem = demand[oi, z] if demand.shape[0] > 0 else 0.0
                    while x != src and pred[x] >= 0:
                        q = pred[x]; L += length[q]
                        if dem > 0:
                            flows[th, q] += dem
                        x = u[q]
                    D[oi, z] = L
    return T, D, flows.sum(axis=0)


def bpr(t0, flow, cap):
    return t0 * (1 + ALPHA * (flow / cap) ** BETA)


def equilibrium(g, demand, background, iters=6, nthreads=15, verbose=False):
    """MSA assignment for one hour of demand (vehicles/hour, nZ x nZ over origins 0..nZ-1).
    background: veh/h already on each edge. Returns edge flows, congested times, skims."""
    origins = np.arange(g["nZ"], dtype=np.int32)
    t = g["t0"].copy(); x = np.zeros_like(t)
    for it in range(iters):
        T, D, y = skim_and_load(origins, g["off"], g["u"], g["v"], t, g["len"], g["nN"], g["nZ"], demand, nthreads)
        x = y if it == 0 else x + (y - x) / (it + 1)
        t = bpr(g["t0"], x + background, g["cap"])
        if verbose:
            print(f"  it {it}: VHT {np.sum((x) * t) / 3600:,.0f}")
    T, D, _ = skim_and_load(origins, g["off"], g["u"], g["v"], t, g["len"], g["nN"], g["nZ"], np.zeros((0, 0)), nthreads)
    return x, t, T, D
