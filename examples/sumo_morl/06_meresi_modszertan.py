"""
06 – Hurokdetektoros mérési módszertan: összevetés valóságban mérhető referenciákkal.

A szkript a T-csomópont minden bejövő sávján több helyre szimpla (S) és dupla (D)
hurkot tesz, és minden hurokból becsült forgalmi jellemzőt összevet egy olyan
referenciával, amely a valóságban is mérhető:

* drón/videó trajektória (1 s-os helyzet és sebesség) -> Edie-féle sűrűség,
  forgalom, tér-átlagsebesség; sorhossz; megállások; járműszám a szakaszon,
* rendszámfelismerés (ANPR) a szakasz két végén -> egyedi menetidő,
* keresztmetszeti radar/videó -> áthaladás, pillanatnyi sebesség, járműhossz.

A hurok oldalon csak a vezérlőben is naplózott adatot használjuk: járművenként a
be- és kilépés időbélyegét (``--time-res`` felbontásra kerekítve), valamint a
jelzésállapotot.

Kimenet (``--out`` mappa):
    meroszamok.csv           – R², NRMSE, torzítás változónként, konfigurációnként
    osszefoglalo.md          – táblázatok
    abra1_ut_ido.png         – út–idő diagram a hurkokkal és a becsült sorvéggel
    abra2_hibaterkep.png     – R² hőtérkép: változó × hurokkonfiguráció, forgalmi szintenként
    abra3_hiba_pozicio.png   – helyi változók NRMSE-je a hurok helyének függvényében (S vs D)
    abra4_alapdiagram.png    – q–k és v–k alapdiagram: referencia vs szimpla vs dupla hurok
    abra5_szoras.png         – becslés vs referencia szórásdiagramok
    abra6_idosor.png         – sebesség és sűrűség idősor egy pozícióban

Futtatás (a repó gyökeréből):
    python examples/sumo_morl/06_meresi_modszertan.py                  # teljes (lassabb)
    python examples/sumo_morl/06_meresi_modszertan.py --duration 900 --seeds 1   # gyors próba
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sumo_morl import Demand
from sumo_morl.env import _import_traci
from sumo_morl.estimators import LaneLoopEstimator, LoopSample
from sumo_morl.scenario import TJunctionScenario
from sumo_morl.sumo_utils import find_sumo_binary

LEVELS = {"alacsony": (300, 120), "kozepes": (550, 250), "magas": (700, 330), "tultelitett": (850, 420)}
FLEET = [  # (id, hossz [m], arány, max. sebesség, gyorsulás, lassulás)
    ("auto", 4.5, 0.80, 16.67, 2.6, 4.5),
    ("kisteher", 6.5, 0.10, 16.67, 2.0, 4.0),
    ("teher", 12.0, 0.10, 13.89, 1.2, 3.5),
]
V_FREE = 13.89      # megengedett sebesség [m/s]
JAM = 7.0           # álló járműköz [m]
LEN_VMIN = 4.5      # e sebesség alatt a dupla hurok hosszmérését eldobjuk [m/s]
STOP_V = 1.4        # "álló" küszöb a referenciában (5 km/h, videós sorhossz-definíció)

p = argparse.ArgumentParser(description="Hurokdetektoros mérési módszertan")
p.add_argument("--duration", type=int, default=3600)
p.add_argument("--warmup", type=int, default=300)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--levels", nargs="+", default=list(LEVELS))
p.add_argument("--positions", type=float, nargs="+", default=[5, 30, 60, 90, 120, 180],
               help="hurokpozíciók a stopvonaltól [m]")
p.add_argument("--dual-spacing", type=float, default=5.0, help="dupla hurok két tagjának távolsága [m]")
p.add_argument("--time-res", type=float, default=0.1, help="hurok-időbélyeg felbontása [s]")
p.add_argument("--agg", type=int, default=60, help="helyi változók aggregálási ideje [s]")
p.add_argument("--edie-half", type=float, default=25.0, help="Edie-ablak fél hossza [m]")
p.add_argument("--l-eff", type=float, default=5.0, help="szimpla hurok feltételezett effektív járműhossza [m]")
p.add_argument("--green", type=int, nargs=3, default=[30, 10, 15])
p.add_argument("--out", default="meresi_modszertan")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
POS = [float(x) for x in args.positions]
SEG_POS = [x for x in POS if x >= 20]

traci = _import_traci()
scen = TJunctionScenario()
plan = scen.plan
lanes = sorted({d.lane_id for d in scen.detectors})
lane_len = {d.lane_id: d.pos + 3.0 for d in scen.detectors if d.kind == "stopline"}


# ------------------------------------------------------------------ szimuláció
def write_routes(level, seed, wd):
    main, side = LEVELS[level]
    f = Demand.constant(main=main, side=side).write_routes(os.path.join(wd, f"{level}_{seed}.rou.xml"), args.duration)
    tree = ET.parse(f)
    root = tree.getroot()
    for vt in root.findall("vType"):
        root.remove(vt)
    dist = ET.Element("vTypeDistribution", id="car")
    for vid, length, prob, vmax, acc, dec in FLEET:
        ET.SubElement(dist, "vType", id=vid, length=str(length), minGap="2.5", accel=str(acc), decel=str(dec),
                      sigma="0.5", maxSpeed=str(vmax), probability=str(prob),
                      vClass="truck" if vid == "teher" else "passenger")
    root.insert(0, dist)
    tree.write(f, encoding="utf-8", xml_declaration=True)
    return f


def write_loops(path):
    root = ET.Element("additional")
    for ln in lanes:
        L = lane_len[ln]
        ET.SubElement(root, "inductionLoop", id=f"{ln}|stop", lane=ln, pos=f"{L - 3.0:.2f}", period="3600", file="NUL")
        for x in POS:
            ET.SubElement(root, "inductionLoop", id=f"{ln}|S{x:g}", lane=ln, pos=f"{L - x:.2f}", period="3600", file="NUL")
            ET.SubElement(root, "inductionLoop", id=f"{ln}|U{x:g}", lane=ln, pos=f"{L - x - args.dual_spacing:.2f}",
                          period="3600", file="NUL")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def schedule():
    seq = []
    for ph in range(plan.n_phases):
        seq += [plan.green_state(ph)] * args.green[ph]
        for state, dur in plan.transition(ph, (ph + 1) % plan.n_phases):
            seq += [state] * dur
    return seq


def simulate(level, seed, wd):
    rou = write_routes(level, seed, wd)
    add = os.path.join(wd, "loops.add.xml")
    write_loops(add)
    label = f"m{level}{seed}{time.time_ns()}"
    traci.start([find_sumo_binary("sumo"), "-n", scen.net_file, "-r", rou, "-a", add, "--seed", str(seed),
                 "--no-step-log", "true", "--no-warnings", "true", "--time-to-teleport", "-1"], label=label)
    c = traci.getConnection(label)
    links = c.trafficlight.getControlledLinks(scen.tls_id)
    lane_links = {ln: [i for i, l in enumerate(links) if l and l[0][0] == ln] for ln in lanes}
    sched = schedule()
    loop_ids = c.inductionloop.getIDList()
    rec = {d: {} for d in loop_ids}          # hurok -> {jármű: [be, ki, hossz]}
    traj, green_rows, vlen = [], [], {}
    for t in range(args.duration):
        state = sched[t % len(sched)]
        c.trafficlight.setRedYellowGreenState(scen.tls_id, state)
        c.simulationStep()
        now = t + 1
        for d in loop_ids:
            for vid, length, t_in, t_out, _ in c.inductionloop.getVehicleData(d):
                r = rec[d].setdefault(vid, [t_in, -1.0, length])
                if t_out >= 0:
                    r[1] = t_out
        for ln in lanes:
            L = lane_len[ln]
            green_rows.append((now, ln, any(state[i] in "Gg" for i in lane_links[ln])))
            for v in c.lane.getLastStepVehicleIDs(ln):
                if v not in vlen:
                    vlen[v] = c.vehicle.getLength(v)
                traj.append((now, ln, v, L - c.vehicle.getLanePosition(v), c.vehicle.getSpeed(v), vlen[v]))
    c.close()
    traj = pd.DataFrame(traj, columns=["t", "lane", "veh", "x", "v", "length"])  # x: stopvonaltól [m] (első lökhárító)
    green = pd.DataFrame(green_rows, columns=["t", "lane", "green"])
    q = args.time_res
    loops = []
    for d, vs in rec.items():
        ln, kind = d.split("|")
        for vid, (ti, to, length) in vs.items():
            if to < 0:
                continue
            loops.append((ln, kind, vid, np.round(ti / q) * q, np.round(to / q) * q, length))
    loops = pd.DataFrame(loops, columns=["lane", "loop", "veh", "t_in", "t_out", "length"])
    return traj, green, loops


# ------------------------------------------------------------------ referencia (drón / ANPR / radar)
def crossings(traj_l, x):
    """Az x keresztmetszeten való áthaladás ideje és sebessége a trajektóriából (lineáris interpoláció)."""
    out = []
    for vid, g in traj_l.groupby("veh", sort=False):
        xs, ts, vs = g.x.values, g.t.values, g.v.values
        idx = np.where((xs[:-1] > x) & (xs[1:] <= x))[0]
        if len(idx):
            i = idx[0]
            w = (xs[i] - x) / max(xs[i] - xs[i + 1], 1e-9)
            out.append((vid, ts[i] + w * (ts[i + 1] - ts[i]), vs[i] + w * (vs[i + 1] - vs[i]), g.length.iloc[0]))
        elif xs[-1] > x and ts[-1] < args.duration and vs[-1] > 0.5:
            # az utolsó minta után egy lépésen belül hagyta el a sávot -> extrapoláció
            out.append((vid, ts[-1] + (xs[-1] - x) / vs[-1], vs[-1], g.length.iloc[0]))
    return pd.DataFrame(out, columns=["veh", "t", "v", "length"])


def exit_times(traj_l):
    """A stopvonal elhagyása: az utolsó minta ideje + a hátralévő út / sebesség."""
    last = traj_l.groupby("veh").last()
    last = last[last.x < 15]
    tt = last.t + last.x / np.maximum(last.v, 1.0)
    return tt


# ------------------------------------------------------------------ helyi változók
def local_metrics(traj_l, loops_l, x, T):
    """Aggregált helyi változók T s-os ablakokban: referencia, szimpla és dupla hurok."""
    t0, t1 = args.warmup, args.duration
    bins = np.arange(t0, t1 + 1, T)
    cr = crossings(traj_l, x)
    S = loops_l[loops_l.loop == f"S{x:g}"].set_index("veh")
    U = loops_l[loops_l.loop == f"U{x:g}"].set_index("veh")
    D = S.join(U[["t_in", "t_out"]].add_suffix("_u"), how="inner").sort_values("t_in")
    D["v"] = args.dual_spacing / np.maximum(D.t_in - D.t_in_u, args.time_res)
    v_out = args.dual_spacing / np.maximum(D.t_out - D.t_out_u, args.time_res)
    ok = (D.v > LEN_VMIN) & (v_out > LEN_VMIN)          # gyorsuló/álló járműre a hossz nem mérhető (Wu & Coifman 2014)
    D["len_est"] = np.where(ok, 0.5 * (D.v + v_out) * (D.t_out - D.t_in), np.nan)
    # az eddig mért hosszak átlaga = a dupla hurok saját effektív járműhossza (kauzális)
    D["L_cum"] = D.len_est.expanding().mean().fillna(args.l_eff)
    # Edie-ablak
    lo, hi = max(0.0, x - args.edie_half), x + args.edie_half
    w = traj_l[(traj_l.x >= lo) & (traj_l.x < hi)]
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        r = {"t": a}
        c = cr[(cr.t >= a) & (cr.t < b)]
        r["q_ref"] = len(c) * 3600 / T
        r["vt_ref"] = c.v.mean() if len(c) else np.nan
        r["len_ref"] = c.length.mean() if len(c) else np.nan
        ww = w[(w.t > a) & (w.t <= b)]
        tts, tds = float(len(ww)), float(ww.v.sum())
        Lw = hi - lo
        r["k_ref"] = tts / (Lw * T) * 1000
        r["vs_ref"] = tds / tts if tts > 0 else np.nan
        s = S[(S.t_in >= a) & (S.t_in < b)]
        occ = (np.minimum(S.t_out, b) - np.maximum(S.t_in, a)).clip(lower=0).sum() / T
        n = len(s)
        r["q_S"] = n * 3600 / T
        r["k_S"] = occ / args.l_eff * 1000
        on = (s.t_out - s.t_in).sum()
        r["vs_S"] = n * args.l_eff / on if n and on > 0 else np.nan
        on_i = (s.t_out - s.t_in).values
        on_i = on_i[on_i > 0]
        r["vt_S"] = float(np.mean(args.l_eff / on_i)) if len(on_i) else np.nan   # járművenkénti g-faktor sebesség átlaga
        d = D[(D.t_in >= a) & (D.t_in < b)]
        r["q_D"] = r["q_S"]
        r["vt_D"] = d.v.mean() if len(d) else np.nan
        r["vs_D"] = len(d) / (1.0 / d.v).sum() if len(d) else np.nan
        L_meas = D.L_cum[D.t_in < b].iloc[-1] if (D.t_in < b).any() else args.l_eff
        r["k_D"] = occ / L_meas * 1000                     # foglaltság / mért átlagos járműhossz
        r["vs_D"] = n * L_meas / on if n and on > 0 and len(d) == 0 else r["vs_D"]
        r["len_D"] = d.len_est.mean() if d.len_est.notna().any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ szakaszváltozók [0, x]
def per_second_samples(loops_l, name, t_end, with_speed=False, spacing=None, up=None):
    rising = np.zeros(t_end + 2)
    occ = np.zeros(t_end + 2)
    spd = np.full(t_end + 2, np.nan)
    s = loops_l[loops_l.loop == name]
    for ti, to in zip(s.t_in.values, s.t_out.values):
        k = int(np.floor(ti)) + 1
        if k <= t_end:
            rising[k] += 1
        for sec in range(int(np.floor(ti)) + 1, min(int(np.ceil(to)), t_end) + 1):
            occ[sec] += max(0.0, min(to, sec) - max(ti, sec - 1))
    if with_speed:
        u = loops_l[loops_l.loop == up].set_index("veh").t_in
        s2 = s.set_index("veh").join(u.rename("t_in_u"), how="inner")
        v = spacing / np.maximum(s2.t_in - s2.t_in_u, args.time_res)
        for ti, vv in zip(s2.t_in.values, v.values):
            k = int(np.floor(ti)) + 1
            if k <= t_end:
                spd[k] = vv if np.isnan(spd[k]) else min(spd[k], vv)
    return rising, np.clip(occ, 0, 1), spd


def segment_metrics(traj_l, loops_l, green_l, x, cyc):
    """Ciklusonkénti szakaszváltozók: referencia, szimpla + stopvonali, dupla + stopvonali hurok."""
    tE = args.duration
    g = green_l.set_index("t").green.reindex(range(tE + 2), fill_value=False).values
    st_r, st_o, _ = per_second_samples(loops_l, "stop", tE)
    a_r, a_o, a_v = per_second_samples(loops_l, f"S{x:g}", tE, True, args.dual_spacing, f"U{x:g}")
    est = {}
    for cfg in ("S", "D"):
        e = LaneLoopEstimator(advance_dist=x, upstream_storage=0.0)
        Q, N, ST, B = np.zeros(tE + 2), np.zeros(tE + 2), np.zeros(tE + 2), np.zeros(tE + 2, bool)
        for t in range(1, tE + 1):
            s0 = e.stops
            adv = LoopSample(int(a_r[t]), a_o[t], None if cfg == "S" or np.isnan(a_v[t]) else float(a_v[t]))
            e.update(adv, LoopSample(int(st_r[t]), st_o[t]), bool(g[t]))
            Q[t], N[t], ST[t], B[t] = min(e.queue, e.capacity), e.n_io, e.stops - s0, e.blocked
        N = np.maximum(0.0, np.cumsum(a_r) - np.cumsum(st_r))   # tiszta input-output: járművek x és a stopvonal között
        est[cfg] = (Q, N, ST, B)
    # referencia másodpercenként
    seg = traj_l[traj_l.x <= x]
    Nref = seg[seg.x > 3.0].groupby("t").size().reindex(range(tE + 2), fill_value=0).values
    Qref = seg[seg.v < STOP_V].groupby("t").size().reindex(range(tE + 2), fill_value=0).values
    beyond = traj_l[(traj_l.x > x) & (traj_l.x <= x + 20) & (traj_l.v < STOP_V)]
    Bref = np.zeros(tE + 2, bool)
    Bref[beyond.t.unique()] = True
    first_stop = seg[seg.v < STOP_V].groupby("veh").t.min()
    STref = np.bincount(first_stop.values.astype(int), minlength=tE + 2)[: tE + 2]
    cr = crossings(traj_l, x).set_index("veh").t
    ex = exit_times(traj_l)
    tt = (ex - cr).dropna()
    tt = tt[(tt > 0) & (tt < 600)]
    tt_df = pd.DataFrame({"t_exit": ex.reindex(tt.index), "tt": tt})
    # ciklusonkénti aggregálás
    rows = []
    for c0 in range(args.warmup - args.warmup % cyc + cyc, tE - cyc + 1, cyc):
        sl = slice(c0 + 1, c0 + cyc + 1)
        r = {"t": c0,
             "N_ref": Nref[sl].mean(), "Qmax_ref": Qref[sl].max(), "delay_ref": Qref[sl].sum(),
             "stops_ref": STref[sl].sum(), "spill_ref": Bref[sl].mean()}
        m = tt_df[(tt_df.t_exit > c0) & (tt_df.t_exit <= c0 + cyc)]
        r["tt_ref"] = m.tt.mean() if len(m) else np.nan
        dep = st_r[sl].sum()
        for cfg, (Q, N, ST, B) in est.items():
            r[f"N_{cfg}"] = N[sl].mean()
            r[f"Qmax_{cfg}"] = Q[sl].max()
            r[f"delay_{cfg}"] = Q[sl].sum()
            r[f"stops_{cfg}"] = ST[sl].sum()
            r[f"spill_{cfg}"] = B[sl].mean()
            r[f"tt_{cfg}"] = N[sl].sum() / dep if dep > 0 else np.nan   # Little-törvény
        rows.append(r)
    return pd.DataFrame(rows), (Q, Qref, Bref)


# ------------------------------------------------------------------ fő ciklus
t_start = time.time()
cyc = len(schedule())
LOCAL, SEGMENT, STORE = [], [], {}
with tempfile.TemporaryDirectory() as wd:
    for level in args.levels:
        for seed in range(args.seeds):
            traj, green, loops = simulate(level, seed, wd)
            for ln in lanes:
                tl, ll, gl = traj[traj.lane == ln], loops[loops.lane == ln], green[green.lane == ln]
                for x in POS:
                    lm = local_metrics(tl, ll, x, args.agg)
                    lm[["level", "seed", "lane", "x"]] = level, seed, ln, x
                    LOCAL.append(lm)
                for x in SEG_POS:
                    sm, _ = segment_metrics(tl, ll, gl, x, cyc)
                    sm[["level", "seed", "lane", "x"]] = level, seed, ln, x
                    SEGMENT.append(sm)
            if seed == 0:
                STORE[level] = (traj, loops, green)
            print(f"  kész: {level} seed={seed} ({time.time() - t_start:.0f} s)", flush=True)
LOCAL = pd.concat(LOCAL, ignore_index=True)
SEGMENT = pd.concat(SEGMENT, ignore_index=True)
LOCAL.to_csv(os.path.join(args.out, "helyi_ablakok.csv.gz"), index=False)
SEGMENT.to_csv(os.path.join(args.out, "szakasz_ciklusok.csv.gz"), index=False)

# ------------------------------------------------------------------ hibamértékek
VARS = [  # (kulcs, megnevezés, szint, mértékegység, konfigurációk)
    ("q", "forgalom q", "helyi", "jármű/h", ("S", "D")),
    ("vt", "idő-átlagsebesség", "helyi", "m/s", ("S", "D")),
    ("vs", "tér-átlagsebesség", "helyi", "m/s", ("S", "D")),
    ("k", "sűrűség k", "helyi", "jármű/km", ("S", "D")),
    ("len", "átlagos járműhossz", "helyi", "m", ("D",)),
    ("N", "járműszám a szakaszon", "szakasz", "jármű", ("S", "D")),
    ("Qmax", "max. sorhossz", "szakasz", "jármű", ("S", "D")),
    ("delay", "álló idő (késés)", "szakasz", "jármű·s", ("S", "D")),
    ("stops", "megállt járművek", "szakasz", "jármű", ("S", "D")),
    ("tt", "menetidő x→stopvonal", "szakasz", "s", ("S", "D")),
]


def metrics(y, yh):
    m = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[m], yh[m]
    if len(y) < 5:
        return dict(n=len(y), r2=np.nan, nrmse=np.nan, bias=np.nan)
    ss = ((y - y.mean()) ** 2).sum()
    rmse = np.sqrt(((y - yh) ** 2).mean())
    return dict(n=len(y), r2=1 - ((y - yh) ** 2).sum() / ss if ss > 0 else np.nan,
                nrmse=rmse / abs(y.mean()) if y.mean() != 0 else np.nan,
                bias=100 * (yh.sum() - y.sum()) / abs(y.sum()) if y.sum() != 0 else np.nan)


res = []
for key, name, lvl, unit, cfgs in VARS:
    df = LOCAL if lvl == "helyi" else SEGMENT
    for (level, x), g in df.groupby(["level", "x"]):
        for cfg in cfgs:
            col = f"{key}_{cfg}"
            if col not in g:
                continue
            m = metrics(g[f"{key}_ref"].values.astype(float), g[col].values.astype(float))
            res.append(dict(level=level, x=x, config=f"{cfg}{x:g}", hurok=cfg, valtozo=name, kulcs=key, szint=lvl,
                            egyseg=unit, **m))
res = pd.DataFrame(res)
res.to_csv(os.path.join(args.out, "meroszamok.csv"), index=False)

order_lv = [l for l in LEVELS if l in args.levels]
with open(os.path.join(args.out, "osszefoglalo.md"), "w", encoding="utf-8") as f:
    f.write(f"# Mérési módszertan – eredmények\n\n{args.duration} s, {args.warmup} s bemelegítés, {args.seeds} seed, "
            f"hurok-időfelbontás {args.time_res} s, aggregálás {args.agg} s (helyi) / ciklus (szakasz), "
            f"szimpla hurok L_eff = {args.l_eff} m, dupla hurok távolság {args.dual_spacing} m.\n\n")
    for metric in ("r2", "nrmse", "bias"):
        f.write(f"\n## {metric}\n\n")
        for level in order_lv:
            t = res[res.level == level].pivot_table(index="valtozo", columns="config", values=metric)
            cols = [f"S{x:g}" for x in POS if f"S{x:g}" in t] + [f"D{x:g}" for x in POS if f"D{x:g}" in t]
            t = t.reindex([v[1] for v in VARS])[cols]
            f.write(f"### {level}\n\n" + t.round(2).to_markdown() + "\n\n")

# ------------------------------------------------------------------ ábrák
plt.rcParams.update({"font.size": 9})
cfg_cols = [f"S{x:g}" for x in POS] + [f"D{x:g}" for x in POS]
var_names = [v[1] for v in VARS]

# 1 – út–idő diagram
lv = "magas" if "magas" in STORE else order_lv[-1]
traj, loops, green = STORE[lv]
ln = "W_C_0"
t0 = args.warmup + 200
tr = traj[(traj.lane == ln) & (traj.t >= t0) & (traj.t < t0 + 300)]
fig, ax = plt.subplots(figsize=(11, 5))
sc = ax.scatter(tr.t, tr.x, c=tr.v * 3.6, s=2, cmap="RdYlGn", vmin=0, vmax=50)
gl = green[(green.lane == ln) & (green.t >= t0) & (green.t < t0 + 300)]
ax.scatter(gl.t, np.full(len(gl), -4), c=np.where(gl.green, "green", "red"), s=6, marker="s")
for x in POS:
    ax.axhline(x, color="black", lw=0.6)
    ax.axhline(x + args.dual_spacing, color="black", lw=0.6, ls=":")
    ax.text(t0 + 301, x, f"S/D {x:g} m", va="center", fontsize=7)
xq = 60.0 if 60.0 in SEG_POS else SEG_POS[0]
_, (Qd, Qref, _) = segment_metrics(traj[traj.lane == ln], loops[loops.lane == ln], green[green.lane == ln], xq, cyc)
ts = np.arange(t0, t0 + 300)
ax.plot(ts, Qref[ts] * JAM, color="blue", lw=1.5, label=f"sorvég, referencia (drón), x≤{xq:g} m")
ax.plot(ts, Qd[ts] * JAM, color="black", lw=1.2, ls="--", label=f"sorvég, dupla hurok D{xq:g} + stopvonal")
ax.set_ylim(-8, max(POS) + 20)
ax.set_xlabel("idő [s]")
ax.set_ylabel("távolság a stopvonaltól [m]")
ax.set_title(f"Út–idő diagram ({ln}, {lv} forgalom): trajektóriák sebesség szerint színezve, vízszintes vonalak = hurkok")
fig.colorbar(sc, ax=ax, label="sebesség [km/h]")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "abra1_ut_ido.png"), dpi=140)

# 2 – hibatérkép
fig, axes = plt.subplots(1, len(order_lv), figsize=(4.2 * len(order_lv), 4.8), sharey=True)
axes = np.atleast_1d(axes)
for ax, level in zip(axes, order_lv):
    t = res[res.level == level].pivot_table(index="valtozo", columns="config", values="r2")
    t = t.reindex(index=var_names, columns=[c for c in cfg_cols if c in t])
    im = ax.imshow(t.values.clip(-0.5, 1), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center", fontsize=6)
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(t.shape[0]), t.index, fontsize=8)
    ax.axvline(len(POS) - 0.5, color="black", lw=1)
    ax.set_title(level)
fig.colorbar(im, ax=axes, label="R² (referenciához)", shrink=0.8)
fig.suptitle("R²: változó × hurokkonfiguráció (S = szimpla, D = dupla, szám = távolság a stopvonaltól [m])")
fig.savefig(os.path.join(args.out, "abra2_hibaterkep.png"), dpi=140, bbox_inches="tight")

# 3 – NRMSE a pozíció függvényében
locv = [("vs", "tér-átlagsebesség"), ("k", "sűrűség k"), ("vt", "idő-átlagsebesség"), ("q", "forgalom q")]
fig, axs = plt.subplots(1, len(locv), figsize=(14, 3.6))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(order_lv)))
for ax, (k, nm) in zip(axs, locv):
    for col, level in zip(cols, order_lv):
        for cfg, ls in (("S", "-"), ("D", "--")):
            g = res[(res.level == level) & (res.kulcs == k) & (res.hurok == cfg)].sort_values("x")
            ax.plot(g.x, g.nrmse, ls, marker="o", ms=3, color=col, label=f"{level} {cfg}" if k == "vs" else None)
    ax.set_title(nm)
    ax.set_xlabel("hurok távolsága a stopvonaltól [m]")
    ax.set_ylabel("NRMSE")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=6, ncol=2)
fig.suptitle("Helyi változók hibája: folytonos = szimpla hurok, szaggatott = dupla hurok")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "abra3_hiba_pozicio.png"), dpi=140)

# 4 – alapdiagram
xf = 60.0 if 60.0 in POS else POS[len(POS) // 2]
g = LOCAL[LOCAL.x == xf]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
axs[0].scatter(g.k_ref, g.q_ref, s=6, c="gray", label="referencia (Edie, drón)")
axs[0].scatter(g.k_S, g.q_S, s=6, c="tab:blue", alpha=0.6, label=f"szimpla hurok (L_eff={args.l_eff} m)")
axs[0].scatter(g.k_D, g.q_D, s=6, c="tab:orange", alpha=0.6, label="dupla hurok (q / v_s)")
axs[0].set_xlabel("sűrűség [jármű/km]")
axs[0].set_ylabel("forgalom [jármű/h]")
axs[1].scatter(g.k_ref, g.vs_ref * 3.6, s=6, c="gray", label="referencia")
axs[1].scatter(g.k_S, g.vs_S * 3.6, s=6, c="tab:blue", alpha=0.6, label="szimpla")
axs[1].scatter(g.k_D, g.vs_D * 3.6, s=6, c="tab:orange", alpha=0.6, label="dupla")
axs[1].set_xlabel("sűrűség [jármű/km]")
axs[1].set_ylabel("tér-átlagsebesség [km/h]")
for ax in axs:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle(f"Alapdiagram {xf:g} m-re a stopvonaltól, minden sáv és forgalmi szint, {args.agg} s-os ablakok")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "abra4_alapdiagram.png"), dpi=140)

# 5 – szórásdiagramok
xs = 60.0 if 60.0 in SEG_POS else SEG_POS[0]
panels = [("vs", "tér-átlagsebesség [m/s]", LOCAL), ("k", "sűrűség [jármű/km]", LOCAL),
          ("len", "járműhossz [m]", LOCAL), ("Qmax", "max. sor [jármű]", SEGMENT),
          ("delay", "álló idő [jármű·s]", SEGMENT), ("tt", "menetidő [s]", SEGMENT),
          ("stops", "megállt járművek", SEGMENT), ("N", "járműszám a szakaszon", SEGMENT)]
fig, axs = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, (k, nm, df) in zip(axs.flat, panels):
    g = df[df.x == xs]
    for cfg, colr in (("S", "tab:blue"), ("D", "tab:orange")):
        if f"{k}_{cfg}" in g:
            ax.scatter(g[f"{k}_ref"], g[f"{k}_{cfg}"], s=5, alpha=0.5, color=colr,
                       label="szimpla" if cfg == "S" else "dupla")
    lim = np.nanmax([g[f"{k}_ref"].max()] + [g[c].max() for c in g if c.startswith(f"{k}_") and c != f"{k}_ref"])
    ax.plot([0, lim], [0, lim], color="black", lw=0.8)
    ax.set_title(nm)
    ax.set_xlabel("referencia")
    ax.set_ylabel("hurokból")
    ax.grid(alpha=0.3)
axs[0, 0].legend(fontsize=7)
fig.suptitle(f"Becslés vs. valóságban mérhető referencia, hurok {xs:g} m-re a stopvonaltól (minden szint és sáv)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "abra5_szoras.png"), dpi=140)

# 6 – idősor
g = LOCAL[(LOCAL.x == xf) & (LOCAL.level == lv) & (LOCAL.seed == 0) & (LOCAL.lane == ln)]
fig, axs = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for k, ax, nm, mul in (("vs", axs[0], "tér-átlagsebesség [km/h]", 3.6), ("k", axs[1], "sűrűség [jármű/km]", 1)):
    ax.plot(g.t, g[f"{k}_ref"] * mul, color="black", lw=1.5, label="referencia (drón, Edie)")
    ax.plot(g.t, g[f"{k}_S"] * mul, color="tab:blue", label="szimpla hurok")
    ax.plot(g.t, g[f"{k}_D"] * mul, color="tab:orange", label="dupla hurok")
    ax.set_ylabel(nm)
    ax.grid(alpha=0.3)
axs[0].legend(fontsize=8)
axs[1].set_xlabel("idő [s]")
fig.suptitle(f"Idősor {xf:g} m-en ({ln}, {lv} forgalom, {args.agg} s-os ablakok)")
fig.tight_layout()
fig.savefig(os.path.join(args.out, "abra6_idosor.png"), dpi=140)

print(res.pivot_table(index=["szint", "valtozo"], columns="config", values="r2").round(2)
      .reindex(columns=cfg_cols).to_string())
print(f"\nKész ({time.time() - t_start:.0f} s). Eredmények: {os.path.abspath(args.out)}")
