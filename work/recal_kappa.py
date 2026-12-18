import numpy as np, json, subprocess, sys
TARGET = 1.84
def run(ks):
    c = dict(np.load("work/calib_premsa.npz", allow_pickle=True)); c["kappa_scale"] = np.float64(ks)
    np.savez("work/calib.npz", **c)
    subprocess.run([".venv-t/bin/python", "model/run_scenario.py", "ref", "{}"], check=True, capture_output=True)
    ci = json.load(open("work/scen/ref.json"))["congestion_index_pm"]; print(ks, ci, flush=True); return ci
k0 = float(np.load("work/calib_premsa.npz")["kappa_scale"]); c0 = 1.772
k1 = k0 * 1.06; c1 = run(k1)
for _ in range(3):
    if abs(c1 - TARGET) < 0.008: break
    k2 = k1 + (TARGET - c1) * (k1 - k0) / (c1 - c0); k0, c0 = k1, c1; k1 = k2; c1 = run(k1)
print("final", k1, c1)
