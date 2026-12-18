"""Run one scenario with frozen constants and write its indicators.

  python model/run_scenario.py ref                       # today, through the scenario pipeline (comparison base)
  python model/run_scenario.py name '{"bus_lanes": 1}'   # any combination of OPTIONS levels
Outputs work/scen/<name>.json (+ .npz with zone/edge layers for the web page when --layers).
"""
import sys, os, json, time, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import abm as A, scenarios as SC, indicators as I

N_ITER = 4


def run(name, spec, layers=False, n_iter=N_ITER):
    t0 = time.time()
    scen = SC.make(spec)
    M = A.Model(scen)
    W = M.W
    base_roads = np.load("work/base/roads.npz")
    for it in range(n_iter):
        A.RNG = np.random.default_rng(1000 + it)        # common random numbers across scenarios
        W.car_skims(); W.transit_skims()
        M.run_choices(seed=500 + it)
        M.assign_roads(iters=4 if it < n_iter - 1 else 10)
        M.assign_transit()
        if it < n_iter - 1:
            W.bus_congestion_feedback(base_roads)
            W.mult = M.bus_mults()                       # the rebuild can renumber routes: realign per-route multipliers
    R = I.compute(M, scen["costs"])
    os.makedirs("work/scen", exist_ok=True)
    priv = {k: R.pop(k) for k in list(R) if k.startswith("_")}
    with open(f"work/scen/{name}.pkl", "wb") as f:
        pickle.dump(priv, f)
    R["spec"] = spec; R["name"] = name; R["runtime_s"] = round(time.time() - t0)
    if name != "ref" and os.path.exists("work/scen/ref.json"):
        Rb = json.load(open("work/scen/ref.json")); pb = pickle.load(open("work/scen/ref.pkl", "rb"))
        R["vs_ref"] = I.compare({**R, **priv}, {**Rb, **pb}, M, None)
    json.dump(R, open(f"work/scen/{name}.json", "w"), indent=1, default=float)
    if layers:
        save_layers(M, name)
    print(f"{name}: {R['runtime_s']}s transit {R['boardings_total']:,} share {R['transit_share']:.3f} delay {R['road_delay_veh_hours']:,} "
          f"CO2 {R['co2_t_day']['total']:,} t/d " + (json.dumps(R.get("vs_ref", {})) if "vs_ref" in R else ""), flush=True)
    return M, R


def save_layers(M, name):
    """Hourly road flows/speeds, line loads and zone indicators for the web page."""
    W = M.W; g = W.g
    np.savez_compressed(f"work/scen/{name}_layers.npz",
                        **{f"x{h}": (W.edge_x[h] + W.edge_bg[h]).astype(np.float32) for h in A.HOURS},
                        **{f"t{h}": W.edge_t[h].astype(np.float32) for h in A.HOURS},
                        seg_load=M.seg_load.astype(np.float32), route_board=M.route_board, stop_board=M.stop_board)
    M.L[["pi", "o", "d", "t_dep", "tmode", "act_to", "tt"]].to_parquet(f"work/scen/{name}_legs.parquet")
    with open(f"work/scen/{name}_tz.pkl", "wb") as f:
        pickle.dump({"tz": {k: v for k, v in W.tz.items()}, "RT": W.RT, "S": W.S}, f)


if __name__ == "__main__":
    name = sys.argv[1]
    spec = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    run(name, spec, layers="--layers" in sys.argv)
