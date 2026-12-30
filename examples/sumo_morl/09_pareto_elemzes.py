"""
09 – A 08-as futások elemzése: hurokból számolt vs. valós Pareto-frontok.

Kérdések:
1. Vezérlő szinten mennyire jól rangsorol a hurokból számolt mérőszám
   (Spearman-féle rangkorreláció a SUMO belső adataival)?
2. Ha a Pareto-frontot hurokból számolt célokkal választjuk ki, a valós
   célokban mennyi hipertérfogatot (HV) veszítünk a valós fronthoz képest?

Futtatás:
    python examples/sumo_morl/09_pareto_elemzes.py --inp pareto_eredmenyek
Kimenet ugyanabba a mappába: rangkorrelacio.csv, frontok.csv, front_*.png.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sumo_morl.morl import hypervolume, pareto_mask

LEVEL_ORDER = ["alacsony", "kozepes", "magas", "tultelitett"]
KEYS = ["kind", "gmin", "pt", "gmax_main", "gmax_other", "g0", "g1", "g2", "hold"]

#: hurokból mérhető jel -> a valós (SUMO belső) párja, magyar név
PAIRS = {
    "est_delay": ("gt_wait", "álló idő / jármű [s]"),
    "io_delay": ("gt_wait", "álló idő / jármű [s] (belépő–stopvonal számlálás)"),
    "est_stops": ("gt_stops", "megállás / jármű"),
    "est_worst": ("gt_worst", "legrosszabb ág késése [s]"),
    "est_qmax": ("gt_qmax", "max. sorhossz [jármű]"),
    "switches_h": ("switches_h", "fázisváltás / óra"),
    "est_throughput_h": ("gt_n", "áteresztett jármű / óra"),
}
EXTRA_GT = [("est_delay", "gt_delay", "teljes időveszteség + beléptetési késés [s]"),
            ("est_delay", "gt_co2", "CO2 / jármű [g] (becslő: álló idő)"),
            ("est_stops", "gt_co2", "CO2 / jármű [g] (becslő: megállás)")]

#: Pareto-front kombinációk: (mért célok, valós célok, név) – mind minimalizálandó
FRONTS = [
    (("est_delay", "est_stops"), ("gt_wait", "gt_stops"), "késés–megállás"),
    (("est_delay", "est_worst"), ("gt_wait", "gt_worst"), "késés–méltányosság"),
    (("est_delay", "switches_h"), ("gt_wait", "switches_h"), "késés–váltásszám"),
    (("io_delay", "est_stops"), ("gt_wait", "gt_stops"), "késés–megállás (belépő IO)"),
    (("est_delay", "est_stops", "est_worst"), ("gt_wait", "gt_stops", "gt_worst"), "3 cél: késés–megállás–méltányosság"),
    (("est_delay", "est_stops"), ("gt_delay", "gt_co2"), "mért: késés–megállás → valós: teljes késés–CO2"),
]
COLORS = {"allapotgep": "#2b6cb0", "fix": "#a0a0a0", "maxpressure": "#d97706"}
NAMES = {"allapotgep": "állapotgép (aktuált)", "fix": "fix idejű", "maxpressure": "max-pressure"}


def front_mask_min(X):
    return pareto_mask(-np.asarray(X, float))


def hv_min(X, ref):
    return hypervolume(-np.asarray(X, float), -np.asarray(ref, float))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inp", default="pareto_eredmenyek")
    args = p.parse_args()
    raw = pd.read_csv(os.path.join(args.inp, "futasok.csv"))
    for k in KEYS:
        if k not in raw:
            raw[k] = np.nan
    raw[KEYS[1:]] = raw[KEYS[1:]].fillna(-1)
    df = raw.groupby(KEYS + ["level"], as_index=False).mean(numeric_only=True)
    levels = [l for l in LEVEL_ORDER if l in set(df.level)]

    # ---------------------------------------------------- 1. rangkorreláció
    rows = []
    for lv in levels:
        g = df[df.level == lv]
        for est, (gt, name) in PAIRS.items():
            rows.append(dict(level=lv, mert=est, valos=gt, nev=name, spearman=spearmanr(g[est], g[gt])[0]))
        for est, gt, name in EXTRA_GT:
            rows.append(dict(level=lv, mert=est, valos=gt, nev=name, spearman=spearmanr(g[est], g[gt])[0]))
    rk = pd.DataFrame(rows)
    rk.to_csv(os.path.join(args.inp, "rangkorrelacio.csv"), index=False)
    print(rk.pivot_table(index=["nev", "mert", "valos"], columns="level", values="spearman", sort=False)[levels]
          .round(2).to_string())

    # ---------------------------------------------------- 2. frontok
    frows = []
    for est_cols, gt_cols, fname in FRONTS:
        for lv in levels:
            g = df[df.level == lv].reset_index(drop=True)
            E, G = g[list(est_cols)].to_numpy(), g[list(gt_cols)].to_numpy()
            me, mg = front_mask_min(E), front_mask_min(G)
            lo, hi = G.min(0), G.max(0)
            Gn = (G - lo) / np.where(hi > lo, hi - lo, 1)
            ref = np.full(G.shape[1], 1.1)
            hv_true, hv_est = hv_min(Gn[mg], ref), hv_min(Gn[me], ref)
            # szigorúbb változat: a normálás csak a két front uniójára (a rossz vezérlők nem "hígítják")
            U = G[me | mg]
            ulo, uhi = U.min(0), U.max(0)
            Un = lambda X: (X - ulo) / np.where(uhi > ulo, uhi - ulo, 1)
            hv_t2, hv_e2 = hv_min(Un(G[mg]), ref), hv_min(Un(G[me]), ref)
            best = {}
            for kind in COLORS:  # melyik vezérlőcsalád adja a valós front pontjait
                best[f"front_{kind}"] = int((mg & (g.kind == kind).to_numpy()).sum())
            frows.append(dict(front=fname, level=lv, n=len(g), n_front_valos=int(mg.sum()),
                              n_front_mert=int(me.sum()), kozos=int((me & mg).sum()),
                              hv_arany=hv_est / hv_true if hv_true > 0 else np.nan,
                              hv_arany_szigoru=hv_e2 / hv_t2 if hv_t2 > 0 else np.nan, **best))
            if len(gt_cols) == 2:
                g.loc[:, "_me"], g.loc[:, "_mg"] = me, mg
                _store.setdefault(fname, {})[lv] = (g, est_cols, gt_cols)
    fr = pd.DataFrame(frows)
    fr.to_csv(os.path.join(args.inp, "frontok.csv"), index=False)
    print()
    print(fr.round(3).to_string(index=False))

    # ---------------------------------------------------- 3. ábrák
    label = {c: n for c, (_, n) in PAIRS.items()}
    label.update({v: n for _, (v, n) in PAIRS.items()})
    label.update({"gt_delay": "teljes időveszteség [s]", "gt_co2": "CO2 / jármű [g]",
                  "gt_wait": "álló idő / jármű [s]", "io_delay": "zónában töltött idő / jármű [s]"})
    for k, (fname, per) in enumerate(_store.items()):
        fig, axes = plt.subplots(2, len(per), figsize=(4.2 * len(per), 7.6), squeeze=False)
        for j, (lv, (g, ec, gc)) in enumerate(per.items()):
            for row, cols, mcol, title in ((0, ec, "_me", "hurokból mérve"), (1, gc, "_mg", "SUMO valós adat")):
                ax = axes[row, j]
                for kind, col in COLORS.items():
                    s = g[g.kind == kind]
                    ax.scatter(s[cols[0]], s[cols[1]], s=12, c=col, alpha=0.45, label=NAMES[kind])
                f = g[g[mcol]].sort_values(cols[0])
                ax.plot(f[cols[0]], f[cols[1]], "k-", lw=1.2, label="Pareto-front (saját tér)")
                if row == 1:  # a mért front pontjai a valós térben
                    m = g[g["_me"]]
                    ax.scatter(m[cols[0]], m[cols[1]], s=48, facecolors="none", edgecolors="#c53030",
                               lw=1.3, label="hurokból választott front")
                ax.set_title(f"{lv} – {title}", fontsize=10)
                ax.set_xlabel(label.get(cols[0], cols[0]), fontsize=8)
                ax.set_ylabel(label.get(cols[1], cols[1]), fontsize=8)
                ax.grid(alpha=0.3)
        axes[1, 0].legend(fontsize=7, loc="best")
        fig.suptitle(f"Pareto-front: {fname}", fontsize=12)
        fig.tight_layout()
        out = os.path.join(args.inp, f"front_{k + 1}.png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("ábra:", out, fname)


_store = {}

if __name__ == "__main__":
    main()
