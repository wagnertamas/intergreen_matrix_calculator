"""
05 – Hurokalapú becslők validálása SUMO-ban.

Kérdés: mennyire pontosan becsülhető csak hurokdetektorokból a sorhossz, a
késés, a megállások száma és a CO2-kibocsátás egy jelzőlámpás csomópontban?

A szkript a T-csomóponton fix idejű programot futtat több forgalmi szinten,
sávonként egy stopvonali hurokkal és több, különböző távolságú advance hurokkal
(egyszerre, egymást nem zavarják). Minden advance-távolságra lefut a
:class:`sumo_morl.estimators.LaneLoopEstimator`, összehasonlításként a belépő
hurkos input-output módszer (:class:`EntryIOEstimator`), és mindet a SUMO
ground truth-hoz (álló járművek, időveszteség, megállások, CO2) mérjük.

Kimenet (``--out`` mappa):
    eredmenyek.csv          – minden mérőszám (szint × távolság × sáv × seed)
    osszefoglalo.md         – táblázatok
    sorhossz_idosor.png     – becsült és valós sorhossz egy példán
    hiba_vs_tavolsag.png    – hibák az advance-távolság függvényében

Futtatás (a repó gyökeréből):
    python examples/sumo_morl/05_hurokbecslok_validalasa.py
    python examples/sumo_morl/05_hurokbecslok_validalasa.py --seeds 5 --duration 3600
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import tempfile
import time
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sumo_morl import Demand
from sumo_morl.env import _import_traci
from sumo_morl.estimators import EntryIOEstimator, LaneLoopEstimator, LoopSample
from sumo_morl.network import INCOMING_EDGES
from sumo_morl.scenario import TJunctionScenario
from sumo_morl.sumo_utils import find_sumo_binary

LEVELS = {  # név: (főirány jármű/óra/irány, mellékág jármű/óra)
    "alacsony": (300, 120),
    "kozepes": (550, 250),
    "magas": (700, 330),
    "tultelitett": (850, 420),
}

p = argparse.ArgumentParser(description="Hurokalapú becslők validálása")
p.add_argument("--duration", type=int, default=3600, help="szimulált idő [s]")
p.add_argument("--warmup", type=int, default=300, help="ennyi másodpercet kihagyunk a kiértékelésből")
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--advance", type=float, nargs="+", default=[30, 60, 90, 120], help="advance hurok távolságok [m]")
p.add_argument("--green", type=int, nargs=3, default=[30, 10, 15], help="fix zöldidők fázisonként [s]")
p.add_argument("--levels", nargs="+", default=list(LEVELS))
p.add_argument("--out", default="hurokbecslo_eredmenyek")
p.add_argument("--dump", action="store_true", help="másodpercenkénti adatok mentése (masodpercenkent.csv.gz)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

traci = _import_traci()
scen = TJunctionScenario()
plan = scen.plan
lanes = sorted({d.lane_id for d in scen.detectors})
lane_len = {d.lane_id: d.pos + 3.0 for d in scen.detectors if d.kind == "stopline"}
STOP_DIST, ENTRY_POS = 3.0, 10.0


def write_loops(path):
    root = ET.Element("additional")
    for ln in lanes:
        L = lane_len[ln]
        ET.SubElement(root, "inductionLoop", id=f"{ln}_stop", lane=ln, pos=f"{L - STOP_DIST:.2f}", period="3600", file="NUL")
        ET.SubElement(root, "inductionLoop", id=f"{ln}_entry", lane=ln, pos=f"{ENTRY_POS:.2f}", period="3600", file="NUL")
        for d in args.advance:
            ET.SubElement(root, "inductionLoop", id=f"{ln}_adv{int(d)}", lane=ln, pos=f"{L - d:.2f}", period="3600", file="NUL")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def fixed_time_schedule():
    """Másodpercenkénti jelzésállapotok egy ciklusra."""
    seq = []
    for ph in range(plan.n_phases):
        seq += [plan.green_state(ph)] * args.green[ph]
        for state, dur in plan.transition(ph, (ph + 1) % plan.n_phases):
            seq += [state] * dur
    return seq


def run(level, seed, workdir):
    main, side = LEVELS[level]
    rou = Demand.constant(main=main, side=side).write_routes(os.path.join(workdir, f"{level}_{seed}.rou.xml"), args.duration)
    add = os.path.join(workdir, "loops.add.xml")
    write_loops(add)
    cmd = [find_sumo_binary("sumo"), "-n", scen.net_file, "-r", rou, "-a", add, "--seed", str(seed),
           "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1",
           "--device.emissions.probability", "1"]
    label = f"{level}_{seed}_{time.time_ns()}"
    traci.start(cmd, label=label)
    c = traci.getConnection(label)
    links = c.trafficlight.getControlledLinks(scen.tls_id)
    lane_links = {ln: [i for i, l in enumerate(links) if l and l[0][0] == ln] for ln in lanes}
    sched = fixed_time_schedule()
    cyc = len(sched)

    det_ids = [f"{ln}_{k}" for ln in lanes for k in ["stop", "entry"] + [f"adv{int(d)}" for d in args.advance]]
    prev = {d: set() for d in det_ids}
    est = {(ln, d): LaneLoopEstimator(advance_dist=d, upstream_storage=(lane_len[ln] - d) / 7.0)
           for ln in lanes for d in args.advance}
    estf = {(ln, d): LaneLoopEstimator(advance_dist=d, entry_dist=lane_len[ln] - ENTRY_POS)
            for ln in lanes for d in args.advance}
    eio = {ln: EntryIOEstimator() for ln in lanes}
    veh_halted = {}
    veh_stopped_once = set()
    rows = []
    for t in range(args.duration):
        state = sched[t % cyc]
        c.trafficlight.setRedYellowGreenState(scen.tls_id, state)
        c.simulationStep()
        samp = {}
        for d in det_ids:
            ids = set(c.inductionloop.getLastStepVehicleIDs(d))
            samp[d] = LoopSample(len(ids - prev[d]), c.inductionloop.getLastStepOccupancy(d) / 100.0)
            prev[d] = ids
        for ln in lanes:
            green = any(state[i] in "Gg" for i in lane_links[ln])
            vids = c.lane.getLastStepVehicleIDs(ln)
            vmax = c.lane.getMaxSpeed(ln)
            halting, timeloss, new_stops, first_stops = 0, 0.0, 0, 0
            for v in vids:
                sp = c.vehicle.getSpeed(v)
                h = sp < 0.1
                halting += h
                timeloss += 1.0 - min(sp, vmax) / vmax
                if h and not veh_halted.get(v, False):
                    new_stops += 1
                    if v not in veh_stopped_once:
                        veh_stopped_once.add(v)
                        first_stops += 1
                veh_halted[v] = h
            row = dict(level=level, seed=seed, t=t, cycle=t // cyc, lane=ln, green=green,
                       gt_queue=halting, gt_timeloss=timeloss, gt_stops=new_stops, gt_stopped_veh=first_stops,
                       gt_co2=c.lane.getCO2Emission(ln) / 1000.0,  # g/s
                       gt_nveh=len(vids), stop_count=samp[f"{ln}_stop"].rising,
                       io_entry=eio[ln].update(samp[f"{ln}_entry"], samp[f"{ln}_stop"]))
            for d in args.advance:
                e = est[(ln, d)]
                st0 = e.stops
                row[f"q_{int(d)}"] = e.update(samp[f"{ln}_adv{int(d)}"], samp[f"{ln}_stop"], green)
                row[f"s_{int(d)}"] = e.stops - st0
                row[f"blk_{int(d)}"] = e.blocked
                f_ = estf[(ln, d)]
                st0 = f_.stops
                row[f"fq_{int(d)}"] = f_.update(samp[f"{ln}_adv{int(d)}"], samp[f"{ln}_stop"], green,
                                                entry=samp[f"{ln}_entry"])
                row[f"fs_{int(d)}"] = f_.stops - st0
            rows.append(row)
    c.close()
    return pd.DataFrame(rows)


t0 = time.time()
frames = []
with tempfile.TemporaryDirectory() as wd:
    for level in args.levels:
        for seed in range(args.seeds):
            frames.append(run(level, seed, wd))
            print(f"  kész: {level} seed={seed}  ({time.time() - t0:.0f} s)", flush=True)
df = pd.concat(frames, ignore_index=True)
df = df[df.t >= args.warmup]
if args.dump:
    df.to_csv(os.path.join(args.out, "masodpercenkent.csv.gz"), index=False)


# ---------------------------------------------------------------- kiértékelés
est_cols = {f"advance {int(d)} m": (f"q_{int(d)}", f"s_{int(d)}") for d in args.advance}
est_cols.update({f"advance {int(d)} m + belépő": (f"fq_{int(d)}", f"fs_{int(d)}") for d in args.advance})
est_cols["belépő IO (jelenlegi)"] = ("io_entry", None)


def r2(y, yhat):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else np.nan


res = []
for (level, ln), g in df.groupby(["level", "lane"]):
    cyc = g.groupby(["seed", "cycle"])
    gt_cyc = cyc.agg(gt_max=("gt_queue", "max"), gt_delay=("gt_queue", "sum"),
                     gt_tl=("gt_timeloss", "sum"), gt_stops=("gt_stops", "sum"), gt_sveh=("gt_stopped_veh", "sum"), gt_co2=("gt_co2", "sum"),
                     thr=("stop_count", "sum"))
    for name, (qc, sc) in est_cols.items():
        e = cyc.agg(e_max=(qc, "max"), e_delay=(qc, "sum"), **({"e_stops": (sc, "sum")} if sc else {}))
        m = gt_cyc.join(e)
        r = dict(level=level, lane=ln, estimator=name,
                 queue_mae_s=float((g[qc] - g.gt_queue).abs().mean()),
                 queue_rmse_s=float(np.sqrt(((g[qc] - g.gt_queue) ** 2).mean())),
                 maxq_mae=float((m.e_max - m.gt_max).abs().mean()),
                 maxq_gt_mean=float(m.gt_max.mean()),
                 delay_err_pct=float(100 * (m.e_delay.sum() - m.gt_delay.sum()) / max(m.gt_delay.sum(), 1)),
                 delay_r2=r2(m.gt_delay, m.e_delay),
                 timeloss_corr=float(np.corrcoef(m.e_delay, m.gt_tl)[0, 1]) if m.e_delay.std() > 0 else np.nan)
        if sc:
            r["stops_err_pct"] = float(100 * (m.e_stops.sum() - m.gt_stops.sum()) / max(m.gt_stops.sum(), 1))
            r["stops_r2"] = r2(m.gt_stops, m.e_stops)
            # megállt járművek (járművenként legfeljebb egy megállás) – ezt méri a hurok
            r["stopped_veh_err_pct"] = float(100 * (m.e_stops.sum() - m.gt_sveh.sum()) / max(m.gt_sveh.sum(), 1))
            # CO2 proxy: lineáris modell [áteresztés, megállás, sor*s] -> CO2, seed szerinti keresztvalidáció
            X = np.c_[np.ones(len(m)), m.thr, m.e_stops, m.e_delay]
            seeds = m.index.get_level_values(0)
            pred = np.zeros(len(m))
            for s in np.unique(seeds):
                tr, te = seeds != s, seeds == s
                if tr.sum() < 4:
                    pred[te] = np.nan
                    continue
                w, *_ = np.linalg.lstsq(X[tr], m.gt_co2.values[tr], rcond=None)
                pred[te] = X[te] @ w
            r["co2_r2_cv"] = r2(m.gt_co2.values, pred) if not np.isnan(pred).any() else np.nan
        res.append(r)
res = pd.DataFrame(res)
res.to_csv(os.path.join(args.out, "eredmenyek.csv"), index=False)

summ = res.groupby(["level", "estimator"]).mean(numeric_only=True).reset_index()
order = {k: i for i, k in enumerate(LEVELS)}
summ = summ.sort_values(["level", "estimator"], key=lambda s: s.map(order) if s.name == "level" else s)
cols = ["level", "estimator", "maxq_gt_mean", "maxq_mae", "queue_mae_s", "delay_err_pct", "delay_r2",
        "timeloss_corr", "stops_err_pct", "stopped_veh_err_pct", "stops_r2", "co2_r2_cv"]
with open(os.path.join(args.out, "osszefoglalo.md"), "w", encoding="utf-8") as f:
    f.write(f"# Hurokbecslők validálása\n\nIdőtartam {args.duration} s (első {args.warmup} s kihagyva), "
            f"{args.seeds} seed, zöldidők {args.green}, sávátlagok.\n\n")
    f.write(summ[cols].round(2).to_markdown(index=False))
    f.write("\n")
print(summ[cols].round(2).to_string(index=False))

# ---------------------------------------------------------------- ábrák
fig, axes = plt.subplots(len(args.levels), 1, figsize=(11, 2.6 * len(args.levels)), sharex=True)
axes = np.atleast_1d(axes)
best = f"q_{int(args.advance[len(args.advance) // 2])}"
for ax, level in zip(axes, args.levels):
    g = df[(df.level == level) & (df.seed == 0) & (df.lane == "W_C_0")]
    g = g[(g.t >= args.warmup) & (g.t < args.warmup + 600)]
    ax.plot(g.t, g.gt_queue, color="black", lw=1.5, label="SUMO valós (álló járművek)")
    ax.plot(g.t, g[best], color="tab:blue", lw=1.2, label=f"becslés, advance {best[2:]} m")
    ax.plot(g.t, g.io_entry, color="tab:orange", lw=1, alpha=0.8, label="belépő IO (jelenlegi)")
    ax.set_ylabel(f"{level}\nsor [jármű]")
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper left", fontsize=8, ncol=3)
axes[-1].set_xlabel("idő [s] (nyugati sáv, seed 0)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "sorhossz_idosor.png"), dpi=130)

adv = res[res.estimator.str.startswith("advance") & ~res.estimator.str.contains("belépő")].copy()
adv["dist"] = adv.estimator.str.extract(r"(\d+)").astype(int)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for level in args.levels:
    a = adv[adv.level == level].groupby("dist").mean(numeric_only=True)
    axs[0].plot(a.index, a.maxq_mae, marker="o", label=level)
    axs[1].plot(a.index, a.delay_err_pct.abs(), marker="o", label=level)
    axs[2].plot(a.index, a.stops_err_pct.abs(), marker="o", label=level)
for ax, t in zip(axs, ["ciklus max. sor MAE [jármű]", "|késés hiba| [%]", "|megállás hiba| [%]"]):
    ax.set_title(t, fontsize=10)
    ax.set_xlabel("advance hurok távolsága [m]")
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "hiba_vs_tavolsag.png"), dpi=130)
print(f"\nKész ({time.time() - t0:.0f} s). Eredmények: {os.path.abspath(args.out)}")
