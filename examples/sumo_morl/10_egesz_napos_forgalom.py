"""
10 – Egész napos forgalom reggeli és esti csúccsal (libsumo), makró adatokkal.

Forgatókönyv: a város **keletre** van.

* Főút (nyugat–kelet): reggel a város felé (W→E) erős, este visszafelé (E→W).
* Mellékút (dél): reggel ez is a város felé megy (S→E, jobbra kanyarodás),
  este visszajön (E→S, a keleti ág balra kanyarodó sávja).
* A kis mozgások (W→S, S→W) egész nap gyengék.

Terhelési szintek (a csúcsórai forgalom a főút egy irányán / a mellékúton, feltételezés):
``kisvaros`` (400/150), ``debrecen`` (650/250), ``budapest`` (900/380 jármű/óra).

Vezérlők: a 08-as sweep legjobb állapotgépe, egy fix idejű terv és max-pressure.

Kimenet (``--out``), 15 perces bontásban ("makró" = aggregált mikro adat):
    makro_savok.csv    – sávonként: SUMO laneData (sűrűség, sebesség, foglaltság,
                         belépett/kilépett jármű, várakozás, időveszteség) +
                         hurokmérések (E1: forgalom, foglaltság, sebesség) +
                         hurokbecslő (átlagos/max. sor, késés, megállás)
    makro_elek.csv     – élenként: SUMO edgeData (a bejövő és kimenő ágakon)
    makro_mozgasok.csv – mozgásonként (honnan→hova), indulási idő szerint:
                         járműszám, átlagos menetidő, időveszteség, megállás, CO2
    napi_osszesito.csv – egész napra vezérlőnként és szintenként
    igeny.csv          – a beadott óránkénti igény mozgásonként
    abra_*.png         – idősorok és alapdiagram

Futtatás (a repó gyökeréből):
    python examples/sumo_morl/10_egesz_napos_forgalom.py --workers 4
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import importlib.util
import multiprocessing as mp
import tempfile
import time
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sumo_morl.network import INCOMING_EDGES, OUTGOING_EDGES
from sumo_morl.scenario import TJunctionScenario
from sumo_morl.sumo_utils import find_sumo_binary

_spec = importlib.util.spec_from_file_location("sweep08", os.path.join(os.path.dirname(__file__), "08_pareto_allapotgep.py"))
sweep08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep08)

PERIOD = 900  # aggregálás [s]

# Óránkénti szorzók a csúcsórához képest (0–23 óra). Tipikus városkörnyéki alak:
# reggeli csúcs 7–8 h a város felé, délutáni csúcs 16–17 h kifelé.
BEFELE = [.06, .04, .03, .03, .05, .15, .45, .90, 1.0, .70, .55, .50,
          .50, .50, .50, .55, .60, .60, .50, .40, .30, .22, .15, .10]
KIFELE = [.08, .05, .03, .03, .04, .08, .20, .35, .40, .40, .45, .50,
          .50, .55, .60, .80, .95, 1.0, .75, .55, .40, .30, .20, .12]
VEGYES = [(a + b) / 2 for a, b in zip(BEFELE, KIFELE)]

LEVELS = {"kisvaros": (400, 150), "debrecen": (650, 250), "budapest": (900, 380)}


def hourly_demand(level):
    """``{(honnan, hova): [24 óránkénti jármű/óra]}``."""
    qm, qs = LEVELS[level]
    return {
        ("W", "E"): [qm * f for f in BEFELE],            # főút, be a városba
        ("E", "W"): [qm * f for f in KIFELE],            # főút, ki a városból
        ("S", "E"): [0.75 * qs * f for f in BEFELE],     # mellékút, a város felé
        ("E", "S"): [0.75 * qs * f for f in KIFELE],     # vissza a mellékútra (balra)
        ("S", "W"): [0.25 * qs * f for f in VEGYES],
        ("W", "S"): [0.15 * qs * f for f in VEGYES],
    }


def write_routes(path, level):
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", vClass="passenger", length="4.5", minGap="2.5",
                  accel="2.6", decel="4.5", sigma="0.5", maxSpeed="16.67")
    dem = hourly_demand(level)
    for (a, b) in dem:
        ET.SubElement(root, "route", id=f"r_{a}{b}", edges=f"{INCOMING_EDGES[a]} {OUTGOING_EDGES[b]}")
    elems = []
    for (a, b), vals in dem.items():
        for h, v in enumerate(vals):
            if v > 0:
                elems.append((h, dict(id=f"f_{a}{b}_{h}", type="car", route=f"r_{a}{b}", begin=str(h * 3600),
                                      end=str((h + 1) * 3600), period=f"exp({v / 3600.0:.6f})",
                                      departLane="best", departSpeed="max")))
    for _, attrs in sorted(elems, key=lambda e: e[0]):
        ET.SubElement(root, "flow", **attrs)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def write_additional(path, lanes, lane_len, wd):
    root = ET.Element("additional")
    for ln in lanes:
        L = lane_len[ln]
        for k, pos in (("stop", L - sweep08.STOP_DIST), ("adv", L - sweep08.ADV_DIST), ("entry", sweep08.ENTRY_POS)):
            ET.SubElement(root, "inductionLoop", id=f"{ln}_{k}", lane=ln, pos=f"{pos:.2f}", period=str(PERIOD),
                          file=os.path.join(wd, "e1.xml"))
    ET.SubElement(root, "laneData", id="ld", period=str(PERIOD), file=os.path.join(wd, "lane.xml"))
    ET.SubElement(root, "edgeData", id="ed", period=str(PERIOD), file=os.path.join(wd, "edge.xml"))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def controllers():
    return {
        "allapotgep": sweep08.StateMachine(gmin=10, pt=4, gmax_main=70, gmax_other=35),
        "fix": sweep08.FixedTime(50, 15, 25),
        "maxpressure": sweep08.MaxPressure(8),
    }


def run_one(job):
    import libsumo as ls

    cname, level, seed = job
    ctrl = controllers()[cname]
    scen = TJunctionScenario()
    plan = scen.plan
    lanes = sorted({d.lane_id for d in scen.detectors})
    lane_len = {d.lane_id: d.pos + 3.0 for d in scen.detectors if d.kind == "stopline"}
    dur = 24 * 3600
    tag = dict(level=level, controller=cname, seed=seed)
    with tempfile.TemporaryDirectory() as wd:
        rou = os.path.join(wd, "r.rou.xml")
        write_routes(rou, level)
        add = os.path.join(wd, "a.add.xml")
        write_additional(add, lanes, lane_len, wd)
        trip = os.path.join(wd, "trip.xml")
        ls.start([find_sumo_binary("sumo"), "-n", scen.net_file, "-r", rou, "-a", add, "--seed", str(seed),
                  "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1",
                  "--device.emissions.probability", "1", "--tripinfo-output", trip,
                  "--tripinfo-output.write-unfinished", "true", "--end", str(dur)])
        m = sweep08.Measurement(ls, scen, lanes, lane_len)
        phase, t_green, trans, target = 0, 0, [], None
        rows, cur, pend = [], None, []
        switches = np.zeros(dur // PERIOD)
        for t in range(dur):
            k = t // PERIOD
            if cur is None or cur["k"] != k:
                if cur is not None:
                    rows += _flush(cur, lanes, tag)
                cur = dict(k=k, acc={ln: dict(q=0.0, qmax=0.0, stops=0.0, thr=0.0, halt=0.0, haltmax=0) for ln in lanes},
                           pending=0)
            if trans:
                state = trans.pop(0)
                if not trans:
                    phase, t_green = target, 0
            else:
                nxt = ctrl.decide(phase, t_green, m)
                if nxt != phase:
                    switches[k] += 1
                    trans = [s for s, d in plan.transition(phase, nxt) for _ in range(int(d))]
                    target = nxt
                    state = trans.pop(0)
                    if not trans:
                        phase, t_green = target, 0
                else:
                    state = plan.green_state(phase)
                    t_green += 1
            ls.trafficlight.setRedYellowGreenState(scen.tls_id, state)
            ls.simulationStep()
            o = m.update(state)
            for ln in lanes:
                a = cur["acc"][ln]
                a["q"] += o[ln]["q"]
                a["qmax"] = max(a["qmax"], o[ln]["q"])
                a["stops"] += o[ln]["stops"]
                a["thr"] += o[ln]["thr"]
                h = ls.lane.getLastStepHaltingNumber(ln)
                a["halt"] += h
                a["haltmax"] = max(a["haltmax"], h)
            cur["pending"] = max(cur["pending"], len(ls.simulation.getPendingVehicles()))
        rows += _flush(cur, lanes, tag)
        ls.close()
        est = pd.DataFrame(rows)
        pend = est.groupby("t_begin").pending_max.first()
        lane = _read_meandata(os.path.join(wd, "lane.xml"), "lane", tag)
        edge = _read_meandata(os.path.join(wd, "edge.xml"), "edge", tag)
        e1 = _read_e1(os.path.join(wd, "e1.xml"))
        trips = _read_trips(trip, tag)
    # sávonkénti makró tábla: SUMO laneData + hurok (E1) + becslő
    lane = lane.rename(columns={"id": "lane"})
    lane = lane.merge(est.drop(columns=["pending_max"]), on=["level", "controller", "seed", "t_begin", "lane"], how="left")
    lane = lane.merge(e1, on=["t_begin", "lane"], how="left")
    sw = pd.DataFrame(dict(t_begin=np.arange(len(switches)) * PERIOD, fazisvaltas=switches))
    sw = sw.assign(beleptetesre_var_max=sw.t_begin.map(pend).values, **tag)
    return lane, edge, trips, sw


def _flush(cur, lanes, tag):
    out = []
    for ln in lanes:
        a = cur["acc"][ln]
        out.append(dict(**tag, t_begin=cur["k"] * PERIOD, lane=ln, pending_max=cur["pending"],
                        becsult_sor_atlag=a["q"] / PERIOD, becsult_sor_max=a["qmax"],
                        becsult_keses_jarmus=a["q"], becsult_megallas=a["stops"], stopvonal_athaladt=a["thr"],
                        valos_allo_atlag=a["halt"] / PERIOD, valos_allo_max=a["haltmax"]))
    return out


def _read_meandata(path, elem, tag):
    rows = []
    for iv in ET.parse(path).getroot().iter("interval"):
        b = float(iv.get("begin"))
        for e in iv.iter("edge"):
            items = e.findall("lane") if elem == "lane" else [e]
            for x in items:
                d = {k: float(v) if k != "id" else v for k, v in x.attrib.items()}
                d.update(tag, t_begin=b)
                rows.append(d)
    return pd.DataFrame(rows)


def _read_e1(path):
    rows = []
    for x in ET.parse(path).getroot().iter("interval"):
        det = x.get("id")
        ln, kind = det.rsplit("_", 1)
        rows.append(dict(t_begin=float(x.get("begin")), lane=ln, kind=kind, flow=float(x.get("flow")),
                         occupancy=float(x.get("occupancy")), speed=float(x.get("speed")),
                         n=float(x.get("nVehContrib"))))
    df = pd.DataFrame(rows).pivot_table(index=["t_begin", "lane"], columns="kind",
                                        values=["flow", "occupancy", "speed", "n"])
    df.columns = [f"hurok_{k}_{v}" for v, k in df.columns]
    return df.reset_index()


def _read_trips(path, tag):
    rows = []
    for x in ET.parse(path).getroot().iter("tripinfo"):
        em = x.find("emissions")
        a, b = x.get("departLane")[0], x.get("arrivalLane", "??")[2] if x.get("arrivalLane") else "?"
        rows.append(dict(depart=float(x.get("depart")), honnan=a, hova=b,
                         menetido=float(x.get("duration")), idovesztes=float(x.get("timeLoss")),
                         beleptetesi_keses=float(x.get("departDelay")), varakozas=float(x.get("waitingTime")),
                         megallas=float(x.get("waitingCount")),
                         co2_g=float(em.get("CO2_abs")) / 1000.0 if em is not None else np.nan))
    df = pd.DataFrame(rows)
    df["t_begin"] = (df.depart // PERIOD) * PERIOD
    g = df.groupby(["t_begin", "honnan", "hova"])
    out = g.agg(jarmu=("depart", "size"), menetido=("menetido", "mean"), idovesztes=("idovesztes", "mean"),
                beleptetesi_keses=("beleptetesi_keses", "mean"), varakozas=("varakozas", "mean"),
                megallas=("megallas", "mean"), co2_g=("co2_g", "mean")).reset_index()
    return out.assign(**tag)


# ============================================================ elemzés, ábrák
def analyse(out, lane, edge, trips, sw):
    lv_order = list(LEVELS)
    # napi összesítő (a járművek indulási ideje szerint súlyozva)
    t = trips.copy()
    t["teljes_keses"] = t.idovesztes + t.beleptetesi_keses
    w = lambda c: (t[c] * t.jarmu).groupby([t.level, t.controller, t.seed]).sum()
    n = t.groupby(["level", "controller", "seed"]).jarmu.sum()
    day = pd.DataFrame({"jarmu": n, "keses_jarmuora": w("teljes_keses") / 3600, "varakozas_jarmuora": w("varakozas") / 3600,
                        "atlag_keses_s": w("teljes_keses") / n, "atlag_megallas": w("megallas") / n,
                        "co2_kg": w("co2_g") / 1000})
    swd = sw.groupby(["level", "controller", "seed"]).agg(fazisvaltas=("fazisvaltas", "sum"),
                                                            max_beleptetesre_var=("beleptetesre_var_max", "max"))
    g = lane.groupby(["level", "controller", "seed"])
    est = pd.DataFrame({"becsult_allo_jarmuora": g.becsult_keses_jarmus.sum() / 3600,   # hurokból
                        "valos_allo_jarmuora": g.valos_allo_atlag.sum() * PERIOD / 3600})  # SUMO, sávokon
    day = day.join(swd).join(est).reset_index()
    summ = day.groupby(["level", "controller"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    summ["level"] = pd.Categorical(summ.level, lv_order, ordered=True)
    summ = summ.sort_values(["level", "controller"])
    summ.to_csv(os.path.join(out, "napi_osszesito.csv"), index=False)
    print(summ.round(1).to_string(index=False))

    # 1. ábra: igény és kiszolgált forgalom, ágankénti átlagos késés a nap folyamán (állapotgép)
    cols = {"W": "#2b6cb0", "E": "#c05621", "S": "#2f855a"}
    fig, axes = plt.subplots(3, len(lv_order), figsize=(5 * len(lv_order), 10), sharex=True)
    for j, lv in enumerate(lv_order):
        L = lane[(lane.level == lv) & (lane.controller == "allapotgep")]
        T = trips[(trips.level == lv) & (trips.controller == "allapotgep")]
        for A, c in cols.items():
            s = L[L.lane.str.startswith(A)].groupby(["seed", "t_begin"]).agg(
                q=("hurok_stop_flow", "sum"), sor=("becsult_sor_atlag", "sum"), valos=("valos_allo_atlag", "sum"))
            s = s.groupby("t_begin").mean()  # ág összesen, a seedek átlaga
            axes[0, j].plot(s.index / 3600, s.q, c=c, label=f"{A} ág")
            axes[1, j].plot(s.index / 3600, s.valos, c=c, label=f"{A} valós")
            axes[1, j].plot(s.index / 3600, s.sor, c=c, ls="--", lw=1, label=f"{A} hurokbecslés")
            d = T[T.honnan == A].copy()
            d["tk"] = (d.idovesztes + d.beleptetesi_keses) * d.jarmu
            d = d.groupby("t_begin")[["tk", "jarmu"]].sum()
            axes[2, j].plot(d.index / 3600, d.tk / d.jarmu, c=c, label=f"{A} ág")
        axes[0, j].set_title(f"{lv} – állapotgép")
        axes[0, j].set_ylabel("stopvonali forgalom [jármű/óra]")
        axes[1, j].set_ylabel("átlagos álló sor [jármű]")
        axes[2, j].set_ylabel("átlagos teljes késés [s/jármű]")
        axes[2, j].set_xlabel("napszak [óra]")
        for i in range(3):
            axes[i, j].grid(alpha=0.3)
            axes[i, j].set_xticks(range(0, 25, 3))
        axes[0, j].legend(fontsize=8)
        axes[1, j].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "abra_idosor.png"), dpi=130)
    plt.close(fig)

    # 2. ábra: vezérlők összevetése – a kereszteződés teljes késése a nap folyamán
    fig, axes = plt.subplots(1, len(lv_order), figsize=(5 * len(lv_order), 3.8))
    for j, lv in enumerate(lv_order):
        for cn, c in (("allapotgep", "#2b6cb0"), ("fix", "#718096"), ("maxpressure", "#d97706")):
            T = trips[(trips.level == lv) & (trips.controller == cn)].copy()
            T["tk"] = (T.idovesztes + T.beleptetesi_keses) * T.jarmu
            d = T.groupby("t_begin")[["tk", "jarmu"]].sum()
            axes[j].plot(d.index / 3600, d.tk / d.jarmu, c=c, label=cn)
        axes[j].set_title(lv)
        axes[j].set_xlabel("napszak [óra]")
        axes[j].set_ylabel("átlagos teljes késés [s/jármű]")
        axes[j].set_yscale("log")
        axes[j].set_xticks(range(0, 25, 3))
        axes[j].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "abra_vezerlok.png"), dpi=130)
    plt.close(fig)

    # 3. ábra: alapdiagram a bejövő ágakon (edgeData, 15 perc)
    E = edge[edge.id.isin(list(INCOMING_EDGES.values())) & (edge.controller == "allapotgep")].copy()
    E["q"] = E.left * 3600 / PERIOD
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for j, (A, e) in enumerate(INCOMING_EDGES.items()):
        for lv, mk in zip(lv_order, ["o", "s", "^"]):
            s = E[(E.id == e) & (E.level == lv)]
            axes[j].scatter(s.density, s.q, s=8, marker=mk, alpha=0.5, label=lv)
        axes[j].set_title(f"{A} ág ({e}) – 15 perces SUMO edgeData")
        axes[j].set_xlabel("sűrűség [jármű/km]")
        axes[j].set_ylabel("kilépő forgalom [jármű/óra]")
        axes[j].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "abra_alapdiagram.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Egész napos forgalom reggeli és esti csúccsal")
    p.add_argument("--levels", nargs="+", default=list(LEVELS))
    p.add_argument("--controllers", nargs="+", default=list(controllers()))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default="egesz_nap_eredmenyek")
    p.add_argument("--csak-elemzes", action="store_true", help="csak az ábrák és az összesítő a meglévő CSV-kből")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.csak_elemzes:
        rd = lambda f: pd.read_csv(os.path.join(args.out, f))
        analyse(args.out, rd("makro_savok.csv"), rd("makro_elek.csv"), rd("makro_mozgasok.csv"), rd("fazisvaltas_beleptetes.csv"))
        sys.exit(0)
    dem = pd.concat([pd.DataFrame({"level": lv, "ora": range(24), **{f"{a}->{b}": v for (a, b), v in hourly_demand(lv).items()}})
                     for lv in args.levels])
    dem.to_csv(os.path.join(args.out, "igeny.csv"), index=False)
    J = [(c, lv, s) for lv in args.levels for c in args.controllers for s in range(args.seeds)]
    print(f"{len(J)} futás (egyenként 24 óra), {args.workers} folyamat", flush=True)
    t0 = time.time()
    res = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, J), 1):
            res.append(r)
            print(f"  {i}/{len(J)}  ({time.time() - t0:.0f} s)", flush=True)
    lane, edge, trips, sw = (pd.concat(x, ignore_index=True) for x in zip(*res))
    lane.to_csv(os.path.join(args.out, "makro_savok.csv"), index=False)
    edge.to_csv(os.path.join(args.out, "makro_elek.csv"), index=False)
    trips.to_csv(os.path.join(args.out, "makro_mozgasok.csv"), index=False)
    sw.to_csv(os.path.join(args.out, "fazisvaltas_beleptetes.csv"), index=False)
    analyse(args.out, lane, edge, trips, sw)
    print("kész:", args.out)
