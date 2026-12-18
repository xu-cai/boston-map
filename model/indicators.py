import os
"""Scenario indicators: mobility, transit, sustainability, affordability, access, economy, money.

All $ in 2026 dollars per year unless stated. Annualisation: weekday x ANNUAL_DAYS.
"""
import numpy as np, pandas as pd
import abm as A

ANNUAL_DAYS = 255 + 0.55 * 110          # weekdays + weekends at ~55% of a weekday
CO2_CAR_G_KM = 400 / 1.609              # EPA typical passenger vehicle ~400 g CO2 per mile
CO2_BUS_KG_KM = 1.40                    # diesel-hybrid 40-ft bus (~4.5 mpg diesel)
CO2_RAIL_KG_TRAINKM = {"rt": 4.0, "cr": 12.0}   # electric 6-car train (~16 kWh/train-km x ISO-NE 0.25 kg/kWh); diesel push-pull
REVENUE_YIELD = 0.65                    # realised fare per nominal single fare: NTD RY2025 fare revenue $440M vs the model's nominal fares x days
                                        # (passes, transfers, reduced fares, evasion, riders outside the model)
GDP_PER_JOB = 180_000                   # Boston MSA GDP per job (BEA ~2023, rounded)
AGG_ELASTICITY = 0.046                  # productivity elasticity to effective density (Graham; UK TAG/US studies 0.02-0.06)
CAR_OWN_COST = 7970                     # $/vehicle/yr ownership: AAA 2025 $11,577 total minus 24c/mile x 15,000 mi


def access_logsums(M, pg):
    """Zone accessibility (log of size-weighted mode-choice logsums), AM peak for work, midday for other."""
    W = M.W
    LS = M.logsums(pg=pg, incb=1)
    if pg == 0:
        size = W.J.C000.values[:W.nC].astype(float); p = 1
    else:
        size = W.size[6] + W.size[7] + W.size[8] + W.size[9]; p = 2
    # outbound (home -> destination) and return (destination -> home) legs separately: a cordon charge is paid
    # only entering the zone, so doubling the outbound leg would count it twice
    pout, pback = (1, 3) if pg == 0 else (2, 2)
    ls = np.log(size + 1e-3)[None, :]
    lse = lambda v: v.max(1) + np.log(np.exp(v - v.max(1)[:, None]).sum(1))
    out = {}
    for seg in (0, 1):
        out[seg] = np.stack([lse(LS[seg, pout] + ls), lse(LS[seg, pback].T + ls)])
    return out, LS


def compute(M, costs=None):
    W, L, P = M.W, M.L, M.P
    g = W.g; m = g["eid"] >= 0
    R = {}
    res = P.hid.values[L.pi.values] >= 0
    pidx = L.pi.values
    tt = M.leg_times(); L["tt"] = tt
    # ---- mobility
    R["trips_per_day"] = int(len(L))
    names = A.MODES
    ms = pd.Series(L.tmode.values).map(dict(enumerate(names))).value_counts(normalize=True)
    R["mode_share"] = {k: round(float(ms.get(k, 0)), 4) for k in names}
    R["transit_share"] = round(float(ms.get("WT", 0) + ms.get("DT", 0)), 4)
    R["sustainable_share"] = round(float(sum(ms.get(k, 0) for k in ["WT", "DT", "WK", "BK", "SB"])), 4)
    R["person_hours_per_day"] = round(float(np.nansum(tt[res]) / 60))
    w = L[(L.act_to == 1) & res].drop_duplicates("pi")
    R["avg_commute_min"] = round(float(np.nanmean(tt[w.index])), 2)
    # ---- roads
    vkm = sum((W.edge_x[h][m] * g["len"][m]).sum() for h in A.HOURS) / 1000
    bgk = sum((W.edge_bg[h][m] * g["len"][m]).sum() for h in A.HOURS) / 1000
    vht = sum(((W.edge_x[h][m] + W.edge_bg[h][m]) * W.edge_t[h][m]).sum() for h in A.HOURS) / 3600
    dly = sum(((W.edge_x[h][m] + W.edge_bg[h][m]) * (W.edge_t[h][m] - g["t0"][m])).sum() for h in A.HOURS) / 3600
    R["road_vkm_modelled"] = round(float(vkm)); R["road_vkm_total"] = round(float(vkm + bgk))
    R["road_delay_veh_hours"] = round(float(dly)); R["road_veh_hours"] = round(float(vht))
    R["congestion_index_pm"] = round(M.congestion_index(), 3)
    R["congestion_index_am"] = round(M.congestion_index(hour=8), 3)
    # ---- transit
    bl = A.boardings_by_line(M)
    R["boardings"] = {k: round(float(v)) for k, v in bl.items()}
    R["boardings_total"] = round(float(bl.sum()))
    z = W.tz; RT = W.RT
    n = np.diff(z["R_off"]); nt = np.diff(z["R_trip_off"])
    bus_km = 0.0; bus_h = 0.0; rt_km = 0.0; cr_km = 0.0
    S = W.S
    for r in range(len(RT)):
        a, b = z["R_data_off"][r], z["R_data_off"][r + 1]
        if b == a:
            continue
        ss = z["R_stops"][z["R_off"][r]:z["R_off"][r + 1]]
        km = np.sum(np.hypot(np.diff(S.x.values[ss]), np.diff(S.y.values[ss]))) * 1.15 / 1000
        arr = z["T_arr"][a:b].reshape(nt[r], n[r]); dep = z["T_dep"][a:b].reshape(nt[r], n[r])
        hrs = (arr[:, -1] - dep[:, 0]).sum() / 3600
        if RT.type.values[r] == 3:
            bus_km += km * nt[r]; bus_h += hrs
        elif RT.type.values[r] == 2:
            cr_km += km * nt[r]
        elif RT.type.values[r] in (0, 1):
            rt_km += km * nt[r]
    R["bus_speed_kmh"] = round(bus_km / max(bus_h, 1), 2)
    R["bus_km"] = round(bus_km); R["rail_train_km"] = round(rt_km); R["cr_train_km"] = round(cr_km)
    # ---- CO2 (t/day): modelled + background road traffic, buses, trains
    co2_car = (vkm + bgk) * CO2_CAR_G_KM / 1e6
    co2_bus = bus_km * CO2_BUS_KG_KM / 1000
    co2_rail = (rt_km * CO2_RAIL_KG_TRAINKM["rt"] + cr_km * CO2_RAIL_KG_TRAINKM["cr"]) / 1000
    R["co2_t_day"] = {"cars": round(co2_car), "buses": round(co2_bus), "rail": round(co2_rail), "total": round(co2_car + co2_bus + co2_rail)}
    # ---- money per leg (out of pocket)
    o, d, p, mo = L.o.values, L.d.values, L.p.values, L.tmode.values
    incb = P.incb.values[pidx]
    fi = np.where(incb == 0, M.lif, 1.0)
    fare = np.zeros(len(L))
    if hasattr(M, "tleg") and len(M.tleg):
        fr = pd.Series(0.0, index=L.index); fr.loc[M.tleg.index] = np.nan_to_num(M.tleg.fare.values); fare = fr.values * fi
    cd = W.car_d[o, d]; park = np.where(L.act_to.values == 1, 0.6 * W.park_day[d], np.minimum(W.park_day[d], W.park_day[d] / 8 * np.maximum(L.dur_h.values, 0.5)))
    toll = W.toll_od[p, o, d]
    car_cost = np.select([mo == A.DA, mo == A.SR, mo == A.TX], [A.OPCOST * cd + park * 0.5 + toll, (A.OPCOST * cd + park * 0.5 + toll) / A.OCC_SR,
                          A.TNC[0] + A.TNC[1] * cd + A.TNC[2] * W.car_t[p, o, d] + toll], 0.0)
    dt_park = np.where((mo == A.DT) & (L.act_from.values == 0), A.DT_PARK, 0.0)
    spend = fare + car_cost + dt_park
    R["fare_revenue_day"] = round(float(fare.sum()))
    vin = np.select([mo == A.DA, mo == A.SR, mo == A.TX], [1.0, 1 / A.OCC_SR, 1.4], 0.0)
    R["charge_revenue_day"] = round(float((toll * vin).sum() * 1.25))      # +25% for unmodelled traffic (trucks, visitors)
    # paid by Inner Core residents: the user benefit covers only them, so the welfare sum uses only their payments
    R["fare_revenue_day_res"] = round(float(fare[res].sum()))
    R["charge_revenue_day_res"] = round(float((toll * vin)[res].sum()))
    # household cost burden (residents): out-of-pocket travel x days + vehicle ownership, as % of income
    hh = pd.read_parquet("work/households.parquet", columns=["hid", "inc", "vc", "gq"]).set_index("hid")
    hid = P.hid.values[pidx]
    sp = pd.Series(spend[res]).groupby(hid[res]).sum() * ANNUAL_DAYS
    H = hh[(hh.gq == 0) & (hh.inc > 0)].join(sp.rename("travel"), how="left").fillna({"travel": 0})
    H["burden"] = (H.travel + H.vc * CAR_OWN_COST) / H.inc
    H["band"] = np.select([H.inc < 50e3, H.inc < 100e3], ["<$50k", "$50-100k"], "$100k+")
    R["cost_burden_pct"] = {b: round(float(np.median(d.burden) * 100), 2) for b, d in H.groupby("band")}
    R["out_of_pocket_per_hh_year"] = {b: round(float(d.travel.mean())) for b, d in H.groupby("band")}
    # ---- access to jobs (AM transit within 45 min, pop-weighted) and logsum accessibility
    tm = W.ts["WT"][1, :W.nC, :, 2]
    jobs = W.J.C000.values
    acc45 = (np.nan_to_num(tm, nan=999) <= 45) @ jobs
    pop = P[P.hid >= 0].zid.value_counts().reindex(range(W.nC)).fillna(0).values
    lowinc = P[(P.hid >= 0) & (P.incb == 0)].zid.value_counts().reindex(range(W.nC)).fillna(0).values
    R["_acc45"] = acc45.astype(np.float32)
    # residents' trips by home zone: transit / car / walk+bike shares
    hz = P.zid.values[pidx]
    z = pd.DataFrame({"z": hz[res], "m": L.tmode.values[res]})
    z["pt"] = z.m.isin([A.WT, A.DT]); z["car"] = z.m.isin([A.DA, A.SR, A.TX]); z["act"] = z.m.isin([A.WK, A.BK])
    R["_zone_shares"] = z.groupby("z")[["pt", "car", "act"]].mean().reindex(range(W.nC)).fillna(0).values.astype(np.float32)
    R["jobs_45min_transit"] = round(float(np.average(acc45, weights=pop)))
    # car trips into the downtown charging zone (validation against the Boston MPO pricing study: -12% at $9)
    import scenarios as SC
    inside = np.zeros(W.nZ, bool); inside[SC.cordon_zones(W.zc)] = True
    carm = L.tmode.isin([A.DA, A.SR, A.TX]).values
    R["car_trips_into_cordon"] = int((carm & inside[L.d.values] & ~inside[L.o.values]).sum())
    R["jobs_45min_transit_lowincome"] = round(float(np.average(acc45, weights=lowinc)))
    ct = W.car_t[1, :W.nC, :]
    R["jobs_30min_car_am"] = round(float(np.average((ct <= 30) @ jobs, weights=pop)))
    accw, LSw = access_logsums(M, 0); acco, _ = access_logsums(M, 2)
    R["_acc_work"] = {k: v.astype(np.float32) for k, v in accw.items()}; R["_acc_other"] = {k: v.astype(np.float32) for k, v in acco.items()}
    # effective density (UK DfT TAG A2.4): ED_j = sum_i E_i / GC_ij, GC = AM generalised minutes (time + money / VOT),
    # car and transit mixed with today's mode shares by origin zone (fixed across scenarios)
    # (compare() re-mixes car/transit with the reference run's shares; the weights here are this run's own)
    # a cordon charge is paid once per round trip, so half of it on each one-way leg
    nC = W.nC; vot = A.VOT[1] / 60
    gcar = W.car_t[1, :nC, :nC] + (A.OPCOST * W.car_d[:nC, :nC] + 0.5 * W.toll_od[1, :nC, :nC]) / vot
    tf = W.ts["WT"][1, :nC, :nC]
    gpt = tf[..., 0] + np.nan_to_num(tf[..., 1], nan=0) / vot
    gpt = np.where(np.isfinite(gpt), gpt, 1e6)
    zs = R["_zone_shares"]; wpt = zs[:, 0] / np.maximum(zs[:, 0] + zs[:, 1], 1e-6)
    gc = np.where(gpt < 1e6, (1 - wpt[:, None]) * gcar + wpt[:, None] * gpt, gcar)
    ed = (jobs[:nC][:, None] / np.maximum(gc, 5)).sum(0)
    R["_gc_parts"] = {"gcar": gcar.astype(np.float16), "gpt": np.minimum(gpt, 6e4).astype(np.float16), "wpt": wpt.astype(np.float32)}   # re-evaluation later
    R["_eff_density"] = ed.astype(np.float32)
    R["homes_added"] = int(sum(W.scen.get("add_households", {}).values()))
    R["residents"] = int((P.hid >= 0).sum())
    R["costs"] = costs or {}
    return R


def compare(Rs, Rb, M, Mb):
    """Benefits of scenario s against reference b (annual $)."""
    W = M.W
    out = {}
    pop_seg = {}
    P = M.P[M.P.hid >= 0]
    bc = A.B_IVT * 60 / A.VOT[1]             # utility per $ (mid income)
    # user benefits: change in zone accessibility (logsum) per trip, x trips by origin zone and purpose
    L = M.L; res = M.P.hid.values[L.pi.values] >= 0
    o = L.o.values; car = M.P.car.values[L.pi.values]
    cs = 0.0
    for key, pg in (("_acc_work", 0), ("_acc_other", 2)):
        sel = res & ((L.pg.values == 0) if pg == 0 else (L.pg.values == 2)) & (o < W.nC) & (L.act_from.values == 0)
        for seg in (0, 1):
            s2 = sel & (car == seg)
            dl = (Rs[key][seg] - Rb[key][seg]).sum(0)[o[s2]]      # outbound + return
            cs += float(dl.sum() / -bc)
    out["user_benefit_year"] = cs * ANNUAL_DAYS
    # agglomeration (wider economic benefit)
    jobs = W.J.C000.values[:W.nC]
    out["agglomeration_gdp_year"] = agglomeration(Rs["_gc_parts"], Rb["_gc_parts"], jobs)
    # CO2 valued at US EPA social cost ~ $190/t (2020$, 2% discount)
    dco2 = Rs["co2_t_day"]["total"] - Rb["co2_t_day"]["total"]
    out["co2_t_year"] = dco2 * ANNUAL_DAYS
    out["co2_value_year"] = -dco2 * ANNUAL_DAYS * 190
    out["fare_revenue_change_year"] = (Rs["fare_revenue_day"] - Rb["fare_revenue_day"]) * ANNUAL_DAYS * REVENUE_YIELD
    out["charge_revenue_year"] = Rs["charge_revenue_day"] * ANNUAL_DAYS
    c = Rs["costs"]
    out["capital_annualised"] = sum(c.get("capital_annualised", {}).values())
    out["operating_year"] = sum(c.get("operating", {}).values())
    out["net_public_cost_year"] = out["capital_annualised"] + out["operating_year"] - out["fare_revenue_change_year"] - out["charge_revenue_year"]
    out["total_benefit_year"] = out["user_benefit_year"] + out["agglomeration_gdp_year"] + out["co2_value_year"]
    out["bcr"] = out["total_benefit_year"] / max(out["capital_annualised"] + out["operating_year"], 1)
    # welfare accounting: fares and charges are transfers already inside the user benefit, so the public side adds them back
    res_rev = ((Rs.get("fare_revenue_day_res", 0) - Rb.get("fare_revenue_day_res", 0)) * REVENUE_YIELD + Rs.get("charge_revenue_day_res", 0)) * ANNUAL_DAYS
    out["revenue_from_residents_year"] = res_rev
    out["net_social_benefit_year"] = out["total_benefit_year"] - (out["capital_annualised"] + out["operating_year"] - res_rev)
    return {k: (round(v) if abs(v) > 10 else round(v, 3)) for k, v in out.items()}


def eff_density(parts, wpt, jobs):
    gcar = parts["gcar"].astype(np.float32); gpt = parts["gpt"].astype(np.float32)
    gc = np.where(gpt < 6e4, (1 - wpt[:, None]) * gcar + wpt[:, None] * gpt, gcar)
    return (jobs[:, None] / np.maximum(gc, 5)).sum(0)


def agglomeration(ps, pb, jobs):
    """Change in GDP from effective density. Car/transit mixed with the REFERENCE run's mode shares in both runs
    (TAG A2.4 holds the weights fixed): with each run's own shares, a shift to the slower-but-cheaper mode would
    raise the average cost and wrongly show better transit lowering productivity."""
    jobs = np.asarray(jobs, float)[:len(pb["wpt"])]
    dln = np.log(eff_density(ps, pb["wpt"], jobs) / eff_density(pb, pb["wpt"], jobs))
    return float(A_GDP(jobs, dln))


def A_GDP(jobs, dln):
    return AGG_ELASTICITY * np.sum(jobs * GDP_PER_JOB * dln)
