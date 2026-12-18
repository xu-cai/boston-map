"""Phase 4: surrogate of the full model + NSGA-II over option packages.

usage:
  python model/optimise.py fit           # fit surrogate on work/scen/*.json, report leave-one-out accuracy
  python model/optimise.py search        # NSGA-II per budget -> work/opt/pareto.json, picks -> work/opt/verify.json
  python model/optimise.py check         # compare surrogate vs full runs of the verified picks

Decision: a level for each of the 11 options. Objectives (all minimised):
  road delay (veh-h/day), -transit share, CO2 (t/day), low-income travel cost burden (%), -economic benefit ($/yr: time + access-led GDP)
Constraint: net public cost per year (capital annualised + operating - fare change - charge revenue) <= budget.
"""
import json, sys, glob, os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from scenarios import OPTIONS, COSTS  # noqa: E402

KEYS = list(OPTIONS)
NLEV = [len(OPTIONS[k]["levels"]) for k in KEYS]
OUT = "work/opt"
os.makedirs(OUT, exist_ok=True)
ANNUAL_DAYS = 255 + 0.55 * 110

# outcome -> how to read it from a result json
TARGETS = {
    "road_delay": lambda r: r["road_delay_veh_hours"],
    "transit_share": lambda r: r["transit_share"],
    "boardings": lambda r: r["boardings_total"],
    "co2": lambda r: r["co2_t_day"]["total"],
    "burden_low": lambda r: r["cost_burden_pct"]["<$50k"],
    "commute": lambda r: r["avg_commute_min"],
    "jobs45": lambda r: r["jobs_45min_transit"],
    "jobs45_low": lambda r: r["jobs_45min_transit_lowincome"],
    "cong_pm": lambda r: r["congestion_index_pm"],
    "user_benefit": lambda r: r.get("vs_ref", {}).get("user_benefit_year", 0),
    "agglomeration": lambda r: r.get("vs_ref", {}).get("agglomeration_gdp_year", 0),
    "fare_change": lambda r: r.get("vs_ref", {}).get("fare_revenue_change_year", 0),
    "charge_rev": lambda r: r.get("vs_ref", {}).get("charge_revenue_year", 0),
    "res_rev": lambda r: r.get("vs_ref", {}).get("revenue_from_residents_year", 0),
}
MONEY = ("user_benefit", "agglomeration", "fare_change", "charge_rev", "res_rev")   # changes vs today, no base level
# option pairs that plausibly interact (compete for or reinforce the same riders/road space)
PAIRS = [("bus_lanes", "bus_freq"), ("bus_freq", "fares"), ("bus_lanes", "cordon"), ("cordon", "parking"), ("cordon", "fares"),
         ("rt_freq", "red_blue"), ("regional_rail", "rt_freq"), ("urban_ring", "bus_freq"), ("tod", "rt_freq"), ("bike", "cordon"),
         ("tod", "regional_rail"), ("cordon", "bus_freq"), ("fares", "regional_rail")]


def features(spec):
    f = []
    for k, n in zip(KEYS, NLEV):
        lv = spec.get(k, 0)
        f += [1.0 if lv == j else 0.0 for j in range(1, n)]
    inten = {k: spec.get(k, 0) / (n - 1) for k, n in zip(KEYS, NLEV)}
    f += [inten[a] * inten[b] for a, b in PAIRS]
    return np.array(f)


NMAIN = sum(n - 1 for n in NLEV)


def fixup():
    """Recompute the money fields of every saved run with the current accounting."""
    from indicators import REVENUE_YIELD
    import pickle, pandas as pd, indicators as I
    ref = json.load(open("work/scen/ref.json"))
    refp = pickle.load(open("work/scen/ref.pkl", "rb"))["_gc_parts"]
    jobs = pd.read_parquet("work/jobs.parquet").sort_index().C000.values
    for p in glob.glob("work/scen/*.json"):
        r = json.load(open(p)); v = r.get("vs_ref")
        if not v:
            continue
        v["fare_revenue_change_year"] = round((r["fare_revenue_day"] - ref["fare_revenue_day"]) * ANNUAL_DAYS * REVENUE_YIELD)
        v["net_public_cost_year"] = v["capital_annualised"] + v["operating_year"] - v["fare_revenue_change_year"] - v["charge_revenue_year"]
        v["agglomeration_gdp_year"] = round(I.agglomeration(pickle.load(open(p[:-5] + ".pkl", "rb"))["_gc_parts"], refp, jobs))
        v["total_benefit_year"] = v["user_benefit_year"] + v["agglomeration_gdp_year"] + v["co2_value_year"]
        v["bcr"] = round(v["total_benefit_year"] / max(v["capital_annualised"] + v["operating_year"], 1), 3)
        res_rev = ((r.get("fare_revenue_day_res", 0) - ref.get("fare_revenue_day_res", 0)) * REVENUE_YIELD + r.get("charge_revenue_day_res", 0)) * ANNUAL_DAYS
        v["revenue_from_residents_year"] = round(res_rev)
        v["net_social_benefit_year"] = round(v["total_benefit_year"] - (v["capital_annualised"] + v["operating_year"] - res_rev))
        json.dump(r, open(p, "w"), indent=1)


GROWTH_FIELDS = ["road_delay_veh_hours", "transit_share", "boardings_total", "avg_commute_min", "jobs_45min_transit", "jobs_45min_transit_lowincome",
                 "congestion_index_pm", "sustainable_share", "car_trips_into_cordon"]
GROWTH_VS = ["user_benefit_year", "agglomeration_gdp_year", "co2_t_year", "co2_value_year", "fare_revenue_change_year", "net_public_cost_year",
             "total_benefit_year", "net_social_benefit_year", "revenue_from_residents_year"]


def growth_adjust(r, disp, ref):
    """Homes near stations is judged against the same homes spread across the Inner Core (growth_<level>):
    subtract the effect of growth itself so the option shows only the effect of *where* homes go."""
    L = r.get("spec", {}).get("tod", 0)
    d = disp.get(L)
    if not L or d is None:
        return r
    r = json.loads(json.dumps(r))
    for f in GROWTH_FIELDS:
        if f in r and f in d:
            r[f] = r[f] - (d[f] - ref[f])
    r["co2_t_day"]["total"] -= d["co2_t_day"]["total"] - ref["co2_t_day"]["total"]
    for k in ("<$50k", "$50-100k", "$100k+"):
        r["cost_burden_pct"][k] -= d["cost_burden_pct"][k] - ref["cost_burden_pct"][k]
    for f in GROWTH_VS:
        if f in r.get("vs_ref", {}) and f in d.get("vs_ref", {}):
            r["vs_ref"][f] -= d["vs_ref"][f]
    r["growth_adjusted"] = True
    return r


def load_runs():
    raw = [json.load(open(p)) for p in sorted(glob.glob("work/scen/*.json"))]
    ref = next(r for r in raw if r["name"] == "ref")
    disp = {r["spec"]["growth_dispersed"]: r for r in raw if r.get("spec", {}).get("growth_dispersed")}
    return [growth_adjust(r, disp, ref) for r in raw if "spec" in r and not r.get("spec", {}).get("growth_dispersed")]


def option_cost(spec):
    """Public capital (annualised) + operating cost: additive over options, taken from the single-option runs
    (the cost of an option does not depend on the model's demand)."""
    singles = {}
    for p in glob.glob("work/scen/single_*.json"):
        r = json.load(open(p)); (k, lv), = r["spec"].items()
        singles[(k, lv)] = r["vs_ref"]["capital_annualised"] + r["vs_ref"]["operating_year"]
    return sum(singles.get((k, lv), np.nan) for k, lv in spec.items() if lv)


class Surrogate:
    def __init__(self, runs, alpha=None):
        ref = next(r for r in runs if r["name"] == "ref")
        self.base = {t: f(ref) for t, f in TARGETS.items()}
        X = np.array([features(r["spec"]) for r in runs])
        self.X = X
        self.names = [r["name"] for r in runs]
        self.Y = {t: np.array([f(r) for r in runs]) - self.base[t] for t, f in TARGETS.items()}
        self.coef, self.alpha, self.loo = {}, {}, {}
        for t, y in self.Y.items():
            best = None
            for a in ([alpha] if alpha else [1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3]):
                e = self._loo(X, y, a)
                if best is None or e < best[0]:
                    best = (e, a)
            self.alpha[t] = best[1]; self.loo[t] = best[0]
            self.coef[t] = self._fit(X, y, best[1])

    @staticmethod
    def _fit(X, y, a):
        # ridge on interactions only; main effects lightly penalised (singles pin them down)
        pen = np.full(X.shape[1], a); pen[:NMAIN] = a * 1e-3
        s = np.abs(y).max() or 1
        return np.linalg.solve(X.T @ X + np.diag(pen), X.T @ (y / s)) * s

    def _loo(self, X, y, a):
        err = []
        for i in range(len(y)):
            if not X[i].any():
                continue
            m = np.arange(len(y)) != i
            c = self._fit(X[m], y[m], a)
            err.append(X[i] @ c - y[i])
        return float(np.sqrt(np.mean(np.square(err)))) if err else np.nan

    def predict(self, spec):
        f = features(spec)
        return {t: self.base[t] + float(f @ c) if t not in MONEY else float(f @ c)
                for t, c in self.coef.items()}

    def dump(self):
        return {"keys": KEYS, "nlev": NLEV, "pairs": PAIRS, "base": self.base,
                "coef": {t: [round(float(v), 6) for v in c] for t, c in self.coef.items()},
                "loo_rmse": {t: round(v, 6) for t, v in self.loo.items()}}


def evaluate(S, spec, cost_tab):
    p = S.predict(spec)
    cost = sum(cost_tab.get((k, lv), 0) for k, lv in spec.items() if lv)
    p["public_cost"] = cost
    p["net_public_cost"] = cost - p["fare_change"] - p["charge_rev"]
    p["co2_value"] = -(p["co2"] - S.base["co2"]) * ANNUAL_DAYS * 190
    p["economic_benefit"] = p["user_benefit"] + p["agglomeration"]
    # fares and charges paid by Inner Core residents are transfers; those paid by visitors are a gain to the region
    p["net_social_benefit"] = p["economic_benefit"] + p["co2_value"] - (cost - p["res_rev"])
    return p


def cost_table():
    tab = {}
    for p in glob.glob("work/scen/single_*.json"):
        r = json.load(open(p)); (k, lv), = r["spec"].items()
        tab[(k, lv)] = r["vs_ref"]["capital_annualised"] + r["vs_ref"]["operating_year"]
    return tab


def search(budgets=(0, 250e6, 500e6, 1000e6)):
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.sampling.rnd import IntegerRandomSampling
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.repair.rounding import RoundingRepair
    from pymoo.optimize import minimize

    S = Surrogate(load_runs()); tab = cost_table()

    class P(ElementwiseProblem):
        def __init__(self, budget):
            super().__init__(n_var=len(KEYS), n_obj=5, n_ieq_constr=1, xl=0, xu=np.array(NLEV) - 1, vtype=int)
            self.budget = budget

        def _evaluate(self, x, out, *a, **k):
            spec = {kk: int(v) for kk, v in zip(KEYS, x) if v}
            e = evaluate(S, spec, tab)
            out["F"] = [e["road_delay"], -e["transit_share"], e["co2"], e["burden_low"], -e["economic_benefit"]]
            out["G"] = [e["net_public_cost"] - self.budget]

    res_all = {}
    for b in budgets:
        alg = NSGA2(pop_size=200, sampling=IntegerRandomSampling(), crossover=SBX(prob=0.9, eta=3, vtype=float, repair=RoundingRepair()),
                    mutation=PM(eta=3, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
        res = minimize(P(b), alg, ("n_gen", 150), seed=7, verbose=False)
        X = np.atleast_2d(res.X).astype(int)
        front = []
        for x in X:
            spec = {k: int(v) for k, v in zip(KEYS, x) if v}
            front.append({"spec": spec, **{k: round(v, 4) for k, v in evaluate(S, spec, tab).items()}})
        res_all[str(int(b))] = front
        print(f"budget {b/1e6:.0f}M: {len(front)} Pareto packages")
    # exhaustive check is cheap too: 3*3*2*3*2*2*4*3*2*2*3 = 93,312 packages
    allp = []
    import itertools
    for lv in itertools.product(*[range(n) for n in NLEV]):
        spec = {k: v for k, v in zip(KEYS, lv) if v}
        e = evaluate(S, spec, tab)
        allp.append((lv, e))
    json.dump({"budgets": res_all}, open(f"{OUT}/pareto.json", "w"))
    return S, tab, res_all, allp


def pick(res_all, S):
    """Best compromise per budget: maximise the mean of the five objectives, each scaled 0-1 between the best and worst
    package on that front (equal weights); plus the single package with the highest net benefit to society overall."""
    picks = {}
    best_nsb = None
    for b, front in res_all.items():
        F = np.array([[f["road_delay"], -f["transit_share"], f["co2"], f["burden_low"], -f["economic_benefit"]] for f in front])
        lo, hi = F.min(0), F.max(0)
        score = ((hi - F) / np.where(hi > lo, hi - lo, 1)).mean(1)
        i = int(np.argmax(score))
        picks[f"best_{int(float(b)/1e6)}M"] = front[i]["spec"]
        for f in front:
            if best_nsb is None or f["net_social_benefit"] > best_nsb[1]["net_social_benefit"]:
                best_nsb = (b, f)
    b, f = best_nsb
    picks[f"nsb_{int(float(b)/1e6)}M"] = f["spec"]
    seen, out = set(), {}
    for n, s in picks.items():
        k = json.dumps(s, sort_keys=True)
        if k not in seen:
            seen.add(k); out[n] = s
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fixup()
        runs = load_runs(); S = Surrogate(runs)
        print(f"{len(runs)} runs")
        for t in TARGETS:
            sd = np.std(S.Y[t][1:]) or 1
            print(f"  {t:15s} LOO RMSE {S.loo[t]:.4g}  (spread of effects {sd:.4g}, R2~{1 - (S.loo[t] / sd) ** 2:.2f})  alpha {S.alpha[t]}")
        json.dump(S.dump(), open(f"{OUT}/surrogate.json", "w"))
    elif cmd == "search":
        S, tab, res_all, allp = search()
        picks = pick(res_all, S)
        json.dump(picks, open(f"{OUT}/verify.json", "w"), indent=1)
        for n, s in picks.items():
            e = evaluate(S, s, tab)
            print(n, s, f"delay {e['road_delay']:.0f} PT {e['transit_share']:.4f} CO2 {e['co2']:.0f} burden {e['burden_low']:.2f} econ {e['economic_benefit']/1e6:.0f}M net cost {e['net_public_cost']/1e6:.0f}M NSB {e['net_social_benefit']/1e6:.0f}M")
        # verification runs use the scenario names directly
        json.dump({f"verify_{n}": s for n, s in picks.items()}, open("work/verify_specs.json", "w"), indent=1)
    elif cmd == "check":
        runs = {r["name"]: r for r in load_runs()}
        picks = json.load(open(f"{OUT}/verify.json"))
        S = Surrogate([r for n, r in runs.items() if not n.startswith("verify_")]); tab = cost_table()
        rows = []
        for n, s in picks.items():
            r = runs.get("verify_" + n)
            if not r:
                continue
            e = evaluate(S, s, tab)
            row = {"name": n}
            for t in ("road_delay", "transit_share", "co2", "burden_low", "user_benefit", "agglomeration"):
                row[t] = (round(e[t], 4), round(TARGETS[t](r), 4))
            rows.append(row); print(row)
        json.dump(rows, open(f"{OUT}/check.json", "w"), indent=1)
