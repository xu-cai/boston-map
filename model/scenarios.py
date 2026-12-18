"""Policy options (levers), how each changes the model inputs, and its cost.

A scenario is a dict {option: level}; level 0 = today. make(spec) returns the scenario dict read by
abm.World plus a cost breakdown. Unit costs are in COSTS (2026 dollars, sources in the page notes).
"""
import numpy as np, pandas as pd
import transit_build as TB

# ---------------- options ----------------
OPTIONS = {
    "bus_lanes":   {"label": "Bus lanes + signal priority on the slowest busy corridors", "levels": ["none", "top 8 corridors", "top 18 corridors"]},
    "bus_freq":    {"label": "Frequent bus network (top 30 routes)", "levels": ["today", "every 10 min, 6am-9pm", "every 6 min, 6am-9pm"]},
    "rt_freq":     {"label": "Subway every 5 min (Green branches 6 min), 6am-9pm", "levels": ["today", "yes"]},
    "regional_rail": {"label": "Commuter rail inside the Inner Core", "levels": ["today", "subway fare at Inner Core stations", "subway fare + trains every 15 min"]},
    "red_blue":    {"label": "Red-Blue Connector (Blue Line to Charles/MGH)", "levels": ["no", "yes"]},
    "urban_ring":  {"label": "Urban Ring crosstown BRT (Chelsea-Sullivan-Kendall-LMA-Ruggles-Nubian-JFK)", "levels": ["no", "yes"]},
    "fares":       {"label": "Fares", "levels": ["today", "50% off for all low-income riders", "fare-free buses", "fare-free buses + 50% off for low-income"]},
    "cordon":      {"label": "Downtown/Back Bay congestion charge (peak/off-peak)", "levels": ["none", "$9 / $3", "$15 / $5"]},
    "parking":     {"label": "Parking prices", "levels": ["today", "+50%"]},
    "bike":        {"label": "Protected bike lanes on main roads of Boston, Cambridge, Somerville, Brookline", "levels": ["today", "yes"]},
    "tod":         {"label": "New homes within 800 m of stations (MBTA Communities zoning)", "levels": ["none", "+20,000 homes", "+50,000 homes"]},
}

KEY_BUS = ['66', '116', '23', '28', '1', '743', '111', '39', '57', '109', '22', '749', '32', '15', '741', '16', '104', '110', '70', '77',
           '9', '751', '47', '21', '742', '455', '86', '31', '73', '7']
CR_INNER = ["CR-Fairmount", "CR-Providence", "CR-Newburyport", "CR-Worcester", "CR-Fitchburg", "CR-Haverhill", "CR-Lowell",
            "CR-Needham", "CR-Franklin", "CR-Kingston", "CR-Greenbush"]
URBAN_RING = [("place-chels", 42.397024, -71.041314), ("place-sull", 42.383975, -71.076994), ("place-lech", 42.371572, -71.076584),
              ("place-knncl", 42.3624908, -71.0861765), (None, 42.3570, -71.0990), ("place-bucen", 42.350082, -71.106865),
              ("place-lngmd", 42.33596, -71.100052), ("place-rugg", 42.336377, -71.088961), ("place-nubn", 42.329544, -71.083982),
              ("place-jfk", 42.320685, -71.052391)]

# ---------------- unit costs (2026 $) — filled from the cost research, see NOTES ----------------
COSTS = {
    # operating: NTD RY2025 MBTA (FTA National Transit Database API), $ per vehicle revenue hour
    "bus_vrh": 341.0,                  # bus, directly operated
    "brt_vrh": 457.0,                  # Silver Line (bus rapid transit)
    "hr_train_vrh": 309.0 * 6,         # heavy rail $309 per car-hour x 6-car trains
    "lr_train_vrh": 382.0 * 2,         # light rail $382 per car-hour x 2-car trains
    "cr_train_vrh": 662.0 * 6,         # commuter rail $662 per car-hour x 6 coaches
    "annual_days": 255 + 0.55 * 110,   # weekday-equivalent days a year
    # capital
    "bus_lane_km": 2.0e6,     # ASSUMPTION: side-running lanes, cameras, signal priority (~$12.6k/signal, MBTA 2017), stop upgrades;
                              # center-running Blue Hill Ave busway is ~$34M/km (FTA 2026) - not assumed here
    "bike_km": 0.1e6,         # Boston quick-build protected lanes ~$150k/mile (City of Boston, 2025)
    "red_blue_capex": 1.06e9, # $850M (2021, MBTA) escalated ~25% to 2026
    "urban_ring_capex": 0.6e9,# ASSUMPTION: 11 km surface BRT at Blue Hill Ave busway unit cost (2007 full Urban Ring Phase 2 was $2.4B with tunnels)
    "cordon_capex": 0.15e9, "cordon_opex": 25e6,   # ASSUMPTION scaled from NYC/Stockholm systems
    "rt_fleet_capex_per_train": 15e6,
    "cr_fleet_capex_per_train": 30e6,
    "bus_capex_per_bus": 1.2e6,
    "crf30": 0.0578, "crf10": 0.1233,   # capital recovery factors at 4%
}


def corridors(n):
    c = pd.read_csv("work/p1/bus_corridors.csv")
    c = c[c.street != "Busway"].head(n)
    return list(zip(c.street, c.town)), float(c.km.sum())


def cordon_zones(zc):
    """Downtown, Back Bay, Seaport, Fenway/Kenmore, South End, North End, West End, Beacon Hill (Boston),
    approximated as Boston block groups within 2.6 km of Downtown Crossing, south of the Charles,
    excluding East Boston and Charlestown."""
    from pyproj import Transformer
    x0, y0 = Transformer.from_crs(4326, 26986, always_xy=True).transform(-71.0605, 42.3555)
    xc, yc = Transformer.from_crs(4326, 26986, always_xy=True).transform(-71.0640, 42.3680)
    d = np.hypot(zc.x - x0, zc.y - y0)
    m = (zc.town == "Boston") & (d < 2600) & ~((zc.y > yc) | (zc.x > x0 + 1700))
    return zc.zid[m].astype(int).tolist()


def make(spec, base_vh=None):
    """Build the scenario dict for abm.World and the cost breakdown (annual $)."""
    spec = {k: int(v) for k, v in spec.items() if int(v) > 0}
    st, trips, stops, routes = TB.base_tables()
    st = st.copy(); st["tseg0"] = st.tseg
    vh = {"bus": 0.0, "rt": 0.0, "lr": 0.0, "cr": 0.0, "brt": 0.0}
    capex = {}; opex = {}
    scen = {"spec": spec}
    changed = set()
    if spec.get("bus_lanes"):
        cor, km = corridors(8 if spec["bus_lanes"] == 1 else 18)
        st, m = TB.bus_lanes(st, stops, cor)
        changed |= set(st.trip_id[m])
        capex["bus lanes"] = km * COSTS["bus_lane_km"] * COSTS["crf10"]
        scen["bus_lane_streets"] = cor
        # a general-traffic lane becomes a bus lane where the road has 2+ lanes per direction
        E = pd.read_parquet("work/road_edges.parquet"); N = pd.read_parquet("work/road_nodes.parquet")
        names = {s for s, t in cor}
        e = E[E.name.isin(names) & ~E.cls.isin(["motorway"])]
        # keep edges in the right towns (nearest zone town)
        from scipy.spatial import cKDTree
        zc = pd.read_parquet("work/zones_core.parquet")
        _, i = cKDTree(np.c_[zc.x, zc.y]).query(np.c_[N.x.values[e.u], N.y.values[e.u]])
        e = e[[(n, t) in set(cor) for n, t in zip(e.name, zc.town.values[i])]]
        scen["cap_factor"] = {int(r.eid): float(max(r.lanes - 1, 1) / r.lanes) if r.lanes >= 2 else 1.0 for r in e.itertuples()}
    if spec.get("bus_freq"):
        hw = 600 if spec["bus_freq"] == 1 else 360
        st, trips, h = TB.fill_frequency(st, trips, KEY_BUS, hw)
        vh["bus"] += h
    if spec.get("rt_freq"):
        st, trips, h1 = TB.fill_frequency(st, trips, ["Red", "Orange", "Blue"], 300)
        st, trips, h2 = TB.fill_frequency(st, trips, ["Green-B", "Green-C", "Green-D", "Green-E"], 360)
        vh["rt"] += h1; vh["lr"] = vh.get("lr", 0) + h2
    crz = None
    if spec.get("regional_rail"):
        zc = pd.read_parquet("work/zones_core.parquet")
        core_stops = stops[stops.municipality.isin(zc.town.unique()) & stops.zone_id.fillna("").str.startswith("CR-zone")].stop_id
        crz = set(core_stops)
        if spec["regional_rail"] == 2:
            st, trips, h = TB.fill_frequency(st, trips, CR_INNER, 900, h0=6, h1=21, truncate_to=crz)
            vh["cr"] += h
    if spec.get("red_blue"):
        st, stops, h = TB.extend_line(st, trips, stops, "Blue", "place-bomnl", (42.3612, -71.0712), "place-chmnl", 120, "Charles/MGH (Blue)")
        vh["rt"] += h
        capex["Red-Blue Connector"] = COSTS["red_blue_capex"] * COSTS["crf30"]
    if spec.get("urban_ring"):
        ll = [(a, b) for _, a, b in URBAN_RING]; par = [p for p, _, _ in URBAN_RING]
        st, trips, stops, routes, h = TB.new_route(st, trips, stops, routes, "UR", "Urban Ring", 3, ll, 18, 30,
                                                   [(5, 6, 900), (6, 20, 360), (20, 24, 720)], parent=par)
        vh["brt"] += h
        capex["Urban Ring BRT"] = COSTS["urban_ring_capex"] * COSTS["crf30"]
    if changed:
        st = st.set_index("trip_id"); sub = TB.retime(st.loc[list(changed)].reset_index()); st = pd.concat([st.drop(index=list(changed)).reset_index(), sub], ignore_index=True)
    free = []
    if spec.get("fares") in (2, 3):
        free = sorted(routes[(routes.route_type == "3")].route_id.tolist())
        scen["free_bus"] = True
    if spec.get("fares") in (1, 3):
        scen["low_income_fare"] = 0.5
    if spec.get("cordon"):
        zc = pd.read_parquet("work/zones_core.parquet")
        scen["cordon_zones"] = cordon_zones(zc)
        pk, op = ((9, 3), (15, 5))[spec["cordon"] - 1]
        scen["cordon_price"] = [op, pk, op, pk, op]
        capex["congestion charge system"] = COSTS["cordon_capex"] * COSTS["crf10"]
        opex["congestion charge operations"] = COSTS["cordon_opex"]
    if spec.get("parking"):
        scen["parking_mult"] = 1.5
    if spec.get("bike"):
        E = pd.read_parquet("work/road_edges.parquet"); N = pd.read_parquet("work/road_nodes.parquet")
        from scipy.spatial import cKDTree
        zc = pd.read_parquet("work/zones_core.parquet")
        _, i = cKDTree(np.c_[zc.x, zc.y]).query(np.c_[N.x.values[E.u], N.y.values[E.u]])
        m = E.cls.isin(["primary", "secondary", "trunk"]) & np.isin(zc.town.values[i], ["Boston", "Cambridge", "Somerville", "Brookline"]) & (E.bike < 2)
        scen["bike_infra"] = {int(e): 2 for e in E.eid[m]}
        km = E.len[m].sum() / 2000
        capex["protected bike lanes"] = km * COSTS["bike_km"] * COSTS["crf30"]
        scen["bike_km"] = float(km)
    if spec.get("growth_dispersed"):
        # comparison case for "tod": the same number of homes spread across the Inner Core like today's housing
        n = 20000 if spec["growth_dispersed"] == 1 else 50000
        hh = pd.read_parquet("work/households.parquet", columns=["zid", "gq"])
        w = hh[hh.gq == 0].zid.value_counts().sort_index()
        add = np.random.default_rng(5).multinomial(n, (w / w.sum()).values)
        scen["add_households"] = {int(z): int(k) for z, k in zip(w.index, add) if k > 0}
    if spec.get("tod"):
        n = 20000 if spec["tod"] == 1 else 50000
        zc = pd.read_parquet("work/zones_core.parquet")
        S = stops[stops.vehicle_type.fillna("3").astype(float).astype(int) != 3]
        from scipy.spatial import cKDTree
        d, _ = cKDTree(S[["x", "y"]].values).query(np.c_[zc.x, zc.y])
        near = zc[(d < 800)]
        w = np.ones(len(near)); w /= w.sum()
        add = np.random.default_rng(5).multinomial(n, w)
        scen["add_households"] = {int(z): int(k) for z, k in zip(near.zid, add) if k > 0}
    # operating cost of added service (vehicle-hours/day x 1.15 layover/deadhead x days)
    D = COSTS["annual_days"] * 1.15
    opex["added bus service"] = vh["bus"] * COSTS["bus_vrh"] * D
    opex["added subway service"] = vh["rt"] * COSTS["hr_train_vrh"] * D + vh["lr"] * COSTS["lr_train_vrh"] * D
    opex["added commuter rail"] = vh["cr"] * COSTS["cr_train_vrh"] * D
    opex["Urban Ring operations"] = vh["brt"] * COSTS["brt_vrh"] * D
    # fleet: peak vehicles = added vehicle-hours in the peak hour
    def peak(vhrs, span=15):
        return vhrs / span * 1.5
    if vh["bus"] + vh["brt"]:
        capex["extra buses"] = peak(vh["bus"] + vh["brt"]) * COSTS["bus_capex_per_bus"] * COSTS["crf10"] * 1.4
    if vh["rt"] + vh["lr"]:
        capex["extra trains"] = peak(vh["rt"] + vh["lr"]) * COSTS["rt_fleet_capex_per_train"] * COSTS["crf30"]
    if vh["cr"]:
        capex["extra commuter trains"] = peak(vh["cr"]) * COSTS["cr_fleet_capex_per_train"] * COSTS["crf30"]
    scen["tt"] = (st, trips, stops, routes, crz, free)
    scen["costs"] = {"capital_annualised": {k: round(v) for k, v in capex.items() if v}, "operating": {k: round(v) for k, v in opex.items() if v},
                     "vehicle_hours_per_day": {k: round(v, 1) for k, v in vh.items()}}
    return scen
