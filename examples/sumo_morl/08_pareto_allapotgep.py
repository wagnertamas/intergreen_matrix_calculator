"""
08 – Pareto-frontok fázisalapú állapotgépes vezérlőkkel, libsumo-val.

Kérdés: a klasszikus vezérlők (Webster/TRANSYT, gap-out aktuált, MOVA, SCATS,
max-pressure) által használt mennyiségek közül melyik mérhető jól **csak
hurokdetektorokból** SUMO-ban, és ha ezekből számolunk célfüggvényt, ugyanazt a
Pareto-frontot kapjuk-e, mint a SUMO "valós" (belső) adataiból?

Mit csinál:

* Fázisalapú állapotgép (NEMA/LISA-jellegű aktuált vezérlő): min zöld ->
  hosszabbítás (időrés az előjelző hurkon, passage time) -> gap-out / max-out ->
  közbenső idő (a repó számolójából) -> következő **igényelt** fázis (a többit
  kihagyja). Ha nincs konfliktusos igény, a fázis zöldben pihen.
* Paraméterrács: min zöld, passage time, max zöld (főirány / többi fázis).
* Referenciák: fix idejű tervek rácsa és max-pressure (becsült sorokkal).
* Minden futásnál két mérőszám-készlet:
    - ``est_*``: csak hurokból (stopvonali + 60 m-es előjelző + belépő hurok,
      :class:`sumo_morl.estimators.LaneLoopEstimator` fúziós változata), illetve
      ``io_*``: a környezet jelenlegi belépő–stopvonal számlálása;
    - ``gt_*``: SUMO tripinfo + sávonkénti álló járművek (csak kiértékelésre).

Kimenet (``--out``): ``futasok.csv`` (minden futás), és az elemzés a
``09_pareto_elemzes.py`` szkriptben.

Futtatás (a repó gyökeréből; libsumo egy folyamatban egy szimulációt enged,
ezért párhuzamos folyamatokkal fut):
    python examples/sumo_morl/08_pareto_allapotgep.py --workers 4
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import itertools
import multiprocessing as mp
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from sumo_morl.estimators import EntryIOEstimator, LaneLoopEstimator, LoopSample
from sumo_morl.scenario import TJunctionScenario
from sumo_morl.sumo_utils import find_sumo_binary
from sumo_morl.traffic import Demand

LEVELS = {  # név: (főirány jármű/óra/irány, mellékág jármű/óra) – mint a 05/06 szkriptben
    "alacsony": (300, 120),
    "kozepes": (550, 250),
    "magas": (700, 330),
    "tultelitett": (850, 420),
}
STOP_DIST, ADV_DIST, ENTRY_POS = 3.0, 60.0, 10.0
ORDER = [0, 1, 2]  # fázissorrend (ciklikus)


# ============================================================ vezérlők
class StateMachine:
    """Aktuált fázisvezérlő véges állapotgépként (csak hurokadatból dönt).

    Állapotok fázisonként: MIN (kötelező min zöld) -> EXT (hosszabbítás, amíg az
    előjelző hurkon az időrés < PT) -> váltás gap-out vagy max-out miatt, ha van
    konfliktusos igény; különben pihenés zöldben. A max zöld a zöld kezdetétől
    számít (európai gyakorlat).
    """

    kind = "allapotgep"

    def __init__(self, gmin, pt, gmax_main, gmax_other):
        self.gmin, self.pt = gmin, pt
        self.gmax = {0: gmax_main, 1: gmax_other, 2: gmax_other}
        self.params = dict(gmin=gmin, pt=pt, gmax_main=gmax_main, gmax_other=gmax_other)

    def decide(self, phase, t_green, m):
        others = [q for q in ORDER if q != phase and m.phase_call(q, phase)]
        if t_green < self.gmin or not others:
            return phase
        gap = m.phase_gap(phase)
        if gap >= self.pt or t_green >= self.gmax[phase]:
            i = ORDER.index(phase)
            for k in range(1, len(ORDER)):  # következő igényelt fázis a sorrendben
                q = ORDER[(i + k) % len(ORDER)]
                if q in others:
                    return q
        return phase


class FixedTime:
    kind = "fix"

    def __init__(self, g0, g1, g2):
        self.g = {0: g0, 1: g1, 2: g2}
        self.params = dict(g0=g0, g1=g1, g2=g2)

    def decide(self, phase, t_green, m):
        if t_green >= self.g[phase]:
            return ORDER[(ORDER.index(phase) + 1) % len(ORDER)]
        return phase


class MaxPressure:
    """Max-pressure becsült sorokkal (a kimenő ágakat üresnek tekintjük)."""

    kind = "maxpressure"

    def __init__(self, hold):
        self.hold = hold
        self.params = dict(hold=hold)

    def decide(self, phase, t_green, m):
        if t_green < self.hold:
            return phase
        press = {q: sum(m.est[ln].total for ln in m.phase_lanes[q]) for q in ORDER}
        best = max(ORDER, key=lambda q: (press[q], q == phase))
        return phase if press[best] <= press[phase] else best


# ============================================================ mérés
class Measurement:
    """Hurokjelek másodpercenkénti olvasása és a becslők léptetése."""

    def __init__(self, ls, scen, lanes, lane_len):
        self.ls, self.lanes = ls, lanes
        plan = scen.plan
        self.phase_lanes = {q: plan.phase_lanes(q) for q in ORDER}
        links = ls.trafficlight.getControlledLinks(scen.tls_id)
        self.lane_links = {ln: [i for i, l in enumerate(links) if l and l[0][0] == ln] for ln in lanes}
        self.prev = {}
        self.calls = {ln: False for ln in lanes}
        self.est = {ln: LaneLoopEstimator(advance_dist=ADV_DIST, entry_dist=lane_len[ln] - ENTRY_POS) for ln in lanes}
        self.io = {ln: EntryIOEstimator() for ln in lanes}
        self.green = {ln: False for ln in lanes}

    def _sample(self, det):
        ids = set(self.ls.inductionloop.getLastStepVehicleIDs(det))
        new = len(ids - self.prev.get(det, set()))
        self.prev[det] = ids
        return LoopSample(new, self.ls.inductionloop.getLastStepOccupancy(det) / 100.0)

    def update(self, state):
        out = {}
        for ln in self.lanes:
            g = any(state[i] in "Gg" for i in self.lane_links[ln])
            self.green[ln] = g
            s, a, e = (self._sample(f"{ln}_{k}") for k in ("stop", "adv", "entry"))
            if not g and (a.rising or s.rising or s.occupancy > 0 or a.occupancy > 0):
                self.calls[ln] = True       # igénybejelentés (latching call)
            if g:
                self.calls[ln] = False
            st0 = self.est[ln].stops
            q = self.est[ln].update(a, s, g, entry=e)
            out[ln] = dict(q=q, stops=self.est[ln].stops - st0, thr=s.rising, io=self.io[ln].update(e, s))
        return out

    def phase_call(self, q, current):
        """Van-e igény a ``q`` fázis olyan sávjain, amelyek most nem zöldek."""
        cur = set(self.phase_lanes[current])
        return any(self.calls[ln] for ln in self.phase_lanes[q] if ln not in cur)

    def phase_gap(self, phase):
        """Időrés: a fázis előjelző hurkain a legutóbbi érzékelés óta eltelt idő [s]."""
        return min(self.ls.inductionloop.getTimeSinceDetection(f"{ln}_adv") for ln in self.phase_lanes[phase])


# ============================================================ egy futás
def write_loops(path, lanes, lane_len):
    root = ET.Element("additional")
    for ln in lanes:
        L = lane_len[ln]
        for k, pos in (("stop", L - STOP_DIST), ("adv", L - ADV_DIST), ("entry", ENTRY_POS)):
            ET.SubElement(root, "inductionLoop", id=f"{ln}_{k}", lane=ln, pos=f"{pos:.2f}", period="3600", file="NUL")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run_one(job):
    import libsumo as ls

    ctrl, level, seed, duration, warmup = job
    scen = TJunctionScenario()
    plan = scen.plan
    lanes = sorted({d.lane_id for d in scen.detectors})
    lane_len = {d.lane_id: d.pos + 3.0 for d in scen.detectors if d.kind == "stopline"}
    with tempfile.TemporaryDirectory() as wd:
        main, side = LEVELS[level]
        rou = Demand.constant(main=main, side=side).write_routes(os.path.join(wd, "r.rou.xml"), duration + warmup)
        add = os.path.join(wd, "loops.add.xml")
        write_loops(add, lanes, lane_len)
        trip = os.path.join(wd, "trip.xml")
        ls.start([find_sumo_binary("sumo"), "-n", scen.net_file, "-r", rou, "-a", add, "--seed", str(seed),
                  "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1",
                  "--device.emissions.probability", "1", "--tripinfo-output", trip,
                  "--tripinfo-output.write-unfinished", "true", "--end", str(duration + warmup)])
        m = Measurement(ls, scen, lanes, lane_len)
        phase, t_green, switches = 0, 0, 0
        trans = []  # hátralévő átmenet-állapotok
        target = None
        acc = {ln: dict(q=0.0, stops=0.0, thr=0.0, io=0.0, qmax=0.0, gt_halt=0.0, gt_qmax=0.0) for ln in lanes}
        for t in range(duration + warmup):
            if trans:
                state = trans.pop(0)
                if not trans:
                    phase, t_green = target, 0
            else:
                nxt = ctrl.decide(phase, t_green, m)
                if nxt != phase:
                    switches += t >= warmup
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
            if t < warmup:
                continue
            for ln in lanes:
                a = acc[ln]
                a["q"] += o[ln]["q"]
                a["stops"] += o[ln]["stops"]
                a["thr"] += o[ln]["thr"]
                a["io"] += o[ln]["io"]
                a["qmax"] = max(a["qmax"], o[ln]["q"])
                h = ls.lane.getLastStepHaltingNumber(ln)
                a["gt_halt"] += h
                a["gt_qmax"] = max(a["gt_qmax"], h)
        pending = len(ls.simulation.getPendingVehicles())
        ls.close()
        trips = []
        for x in ET.parse(trip).getroot().iter("tripinfo"):
            d = dict(x.attrib)
            em = x.find("emissions")
            d["co2_g"] = float(em.get("CO2_abs", 0.0)) / 1000.0 if em is not None else 0.0
            trips.append(d)

    row = dict(kind=ctrl.kind, level=level, seed=seed, switches_h=switches * 3600.0 / duration, pending_end=pending,
               **ctrl.params)
    # --- hurokból (valóságban mérhető)
    app = lambda ln: ln[0]
    thr = sum(acc[ln]["thr"] for ln in lanes)
    row["est_throughput_h"] = thr * 3600.0 / duration
    row["est_delay"] = sum(acc[ln]["q"] for ln in lanes) / max(thr, 1)       # s/jármű (álló idő)
    row["io_delay"] = sum(acc[ln]["io"] for ln in lanes) / max(thr, 1)       # s/jármű (zónában töltött idő)
    row["est_stops"] = sum(acc[ln]["stops"] for ln in lanes) / max(thr, 1)   # megállás/jármű
    row["est_qmax"] = max(acc[ln]["qmax"] for ln in lanes)
    for A in "WES":
        ls_ = [ln for ln in lanes if app(ln) == A]
        row[f"est_delay_{A}"] = sum(acc[ln]["q"] for ln in ls_) / max(sum(acc[ln]["thr"] for ln in ls_), 1)
        row[f"io_delay_{A}"] = sum(acc[ln]["io"] for ln in ls_) / max(sum(acc[ln]["thr"] for ln in ls_), 1)
    row["est_worst"] = max(row[f"est_delay_{A}"] for A in "WES")
    row["io_worst"] = max(row[f"io_delay_{A}"] for A in "WES")
    # --- SUMO belső adat (csak kiértékelés): a bemelegítés után indult járművek
    tr = [x for x in trips if float(x["depart"]) >= warmup]
    f = lambda k: np.array([float(x.get(k, 0.0) or 0.0) for x in tr])
    wait, tl, dd, wc = f("waitingTime"), f("timeLoss"), f("departDelay"), f("waitingCount")
    row["gt_n"] = len(tr)
    row["gt_halt_lane"] = sum(acc[ln]["gt_halt"] for ln in lanes) / max(thr, 1)  # azonos normálás, mint est_delay
    row["gt_wait"] = float(wait.mean()) if len(tr) else np.nan
    row["gt_delay"] = float((tl + dd).mean()) if len(tr) else np.nan         # időveszteség + beléptetési késés
    row["gt_stops"] = float(wc.mean()) if len(tr) else np.nan
    row["gt_qmax"] = max(acc[ln]["gt_qmax"] for ln in lanes)
    row["gt_co2"] = float(f("co2_g").mean()) if len(tr) else np.nan         # g/jármű
    for A in "WES":
        sel = np.array([x["departLane"].startswith(A) for x in tr]) if tr else np.zeros(0, bool)
        row[f"gt_delay_{A}"] = float((tl + dd)[sel].mean()) if sel.any() else np.nan
    row["gt_worst"] = max(row[f"gt_delay_{A}"] for A in "WES")
    return row


def jobs(args):
    ctrls = []
    for gmin, pt, gm, go in itertools.product(args.gmin, args.pt, args.gmax_main, args.gmax_other):
        if gm > gmin and go > gmin:
            ctrls.append(StateMachine(gmin, pt, gm, go))
    for g0, g1, g2 in itertools.product([15, 25, 35, 50], [5, 10, 15], [10, 15, 25]):
        ctrls.append(FixedTime(g0, g1, g2))
    for h in [5, 8, 12, 16, 20]:
        ctrls.append(MaxPressure(h))
    return [(c, lv, s, args.duration, args.warmup) for c in ctrls for lv in args.levels for s in range(args.seeds)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Pareto-frontok állapotgépes vezérlőkkel (libsumo)")
    p.add_argument("--duration", type=int, default=3600)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--levels", nargs="+", default=["kozepes", "magas", "tultelitett"])
    p.add_argument("--gmin", type=int, nargs="+", default=[5, 10])
    p.add_argument("--pt", type=float, nargs="+", default=[1, 2, 3, 4, 6])
    p.add_argument("--gmax-main", type=int, nargs="+", default=[20, 35, 50, 70])
    p.add_argument("--gmax-other", type=int, nargs="+", default=[10, 20, 35])
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--limit", type=int, default=0, help="csak ennyi futás (próbához)")
    p.add_argument("--out", default="pareto_eredmenyek")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    J = jobs(args)
    if args.limit:
        J = J[: args.limit]
    print(f"{len(J)} futás, {args.workers} folyamat", flush=True)
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, J), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(J):
                print(f"  {i}/{len(J)}  ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "futasok.csv"), index=False)
    print("kész:", os.path.join(args.out, "futasok.csv"))
