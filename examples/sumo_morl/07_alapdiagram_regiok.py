"""Alapdiagram-régiók ráillesztése a 06-os mérés helyi ablakaira.

Háromszög alapdiagram (Newell 1993; Daganzo 1994):
    q(k) = min(v_f * k, w * (k_j - k))
Paraméterek a valóságban is mérhető referenciából (drón/Edie):
  v_f : szabad sebesség = a ritka (k < 15 jármű/km) ablakok tér-átlagsebességének 90. percentilise
  k_j : torlódási sűrűség = a referencia-sűrűség 99. percentilise
  w   : visszafelé terjedő hullám = a sorfeloldódási hullám sebessége (drónon/út–idő ábrán mérhető, ~3 m/s)
  q_c : kapacitás = a háromszögből: q_c = w * k_j * v_f / (v_f + w)  (≈ telítési forgalom)
Régiók: szabad (k < k_c), torlódott (k_c <= k <= k_j), k > k_j fizikailag lehetetlen (hurokhiba).
Az "egyezés" a szabad/torlódott besorolás egyezése a referenciával. A háromszög fölötti pontok = fizikailag nem lehetséges
(stacionárius állapotra), ott a pont mérési hibát vagy ablakon belüli állapotkeveredést jelez.

Futtatás:  python examples/sumo_morl/07_alapdiagram_regiok.py --data <06 kimenet>/helyi_ablakok.csv.gz --out <mappa>
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--x", type=float, default=60.0, help="hurok távolsága a stopvonaltól [m]")
ap.add_argument("--w", type=float, default=10.8, help="visszafelé terjedő hullám [km/h]")
ap.add_argument("--all-x", action="store_true", help="minden hurokpozícióra külön ábra")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
D = pd.read_csv(args.data)


def fit_triangle(g):
    ok = g.dropna(subset=["k_ref", "q_ref"])
    vf = float(np.nanpercentile(ok.loc[ok.k_ref < 15, "vs_ref"] * 3.6, 90))  # km/h
    kj = float(np.nanpercentile(ok.k_ref, 99))
    w = args.w
    qc = w * kj * vf / (vf + w)
    kc = qc / vf
    return dict(vf=vf, kj=kj, qc=qc, kc=kc, w=w)


def region(k, p):
    """Rezsim a sűrűség alapján: 0 = szabad (k < k_c), 1 = torlódott (k_c <= k <= k_j), 2 = k > k_j (fizikailag lehetetlen)."""
    return np.where(k < p["kc"], 0, np.where(k <= p["kj"] * 1.02, 1, 2))


def above(k, q, p):
    """A pont a háromszög fölött van: stacionárius állapotban nem fordulhatna elő (ablakon belüli állapotkeveredés)."""
    lim = np.minimum(p["vf"] * k, p["w"] * np.clip(p["kj"] - k, 0, None))
    return q > lim + 60  # 60 s ablakban 1 jármű = 60 jármű/h


SRC = [("ref", "referencia (drón, Edie)", "dimgray"),
       ("S", "szimpla hurok", "tab:blue"),
       ("D", "dupla hurok", "tab:orange")]
NAMES = ["szabad (k<k_c)", "torlódott", "k > k_j (lehetetlen)"]


def plot_x(xf):
    g = D[D.x == xf].copy()
    p = fit_triangle(g)
    rows = []
    rref = region(g.k_ref.values, p)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), sharex=True)
    kk = np.linspace(0, max(p["kj"] * 1.6, 210), 400)
    qq = np.minimum(p["vf"] * kk, p["w"] * np.clip(p["kj"] - kk, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        vv = np.where(kk <= p["kc"], p["vf"], qq / kk)
    kmax = kk[-1]
    for j, (s, nm, col) in enumerate(SRC):
        k, q, v = g[f"k_{s}"].values, g[f"q_{s}"].values, g[f"vs_{s}"].values * 3.6
        r = region(k, p)
        ab = above(k, q, p)
        for ax in axs[:, j]:
            ax.axvspan(0, p["kc"], color="#e5f4e4", zorder=0)
            ax.axvspan(p["kc"], p["kj"], color="#fbebeb", zorder=0)
            ax.axvspan(p["kj"], kmax, color="#f0efec", zorder=0)
            ax.axvline(p["kc"], color="k", lw=0.8, ls=":")
            ax.axvline(p["kj"], color="k", lw=0.8, ls=":")
            ax.grid(alpha=0.3)
        a = axs[0, j]
        a.fill_between(kk, qq, 1300, color="white", alpha=0.0, hatch="///", edgecolor="#c9c9c9", lw=0, zorder=0.5)
        a.plot(kk, qq, "k-", lw=1.6, zorder=3, label="háromszög alapdiagram")
        a.scatter(k, q, s=6, c=col, alpha=0.55, zorder=2)
        a.plot([p["kc"]], [p["qc"]], "ko", ms=5, zorder=4)
        a.annotate(f"kapacitás\nq_c≈{p['qc']:.0f} j/h", (p["kc"], p["qc"]), xytext=(8, 4),
                   textcoords="offset points", fontsize=7)
        a.set_ylim(0, 1300)
        a.set_title(nm)
        a.set_ylabel("forgalom q [jármű/h]")
        b = axs[1, j]
        b.plot(kk, vv, "k-", lw=1.6, zorder=3)
        b.scatter(k, v, s=6, c=col, alpha=0.55, zorder=2)
        b.set_ylim(0, 80)
        b.set_ylabel("tér-átlagsebesség [km/h]")
        b.set_xlabel("sűrűség k [jármű/km]")
        b.set_xlim(0, kmax)
        ok = np.isfinite(k) & np.isfinite(q)
        share = [np.mean(r[ok] == i) for i in range(3)]
        agree = np.mean((r[ok] == 0) == (rref[ok] == 0)) if s != "ref" else 1.0
        a.text(0.98, 0.97, "\n".join(f"{NAMES[i]}: {share[i]*100:.0f}%" for i in range(3))
               + f"\nháromszög fölött: {np.mean(ab[ok])*100:.0f}%"
               + ("" if s == "ref" else f"\nszabad/torlódott egyezik a ref.-fel: {agree*100:.0f}%"),
               transform=a.transAxes, ha="right", va="top", fontsize=7,
               bbox=dict(fc="white", ec="0.7", alpha=0.9))
        rows.append(dict(x=xf, forras=s, szabad=share[0], torlodott=share[1], lehetetlen=share[2], felett=np.mean(ab[ok]), egyezes=agree))
        for lv in sorted(g.level.unique()):
            m = (g.level == lv).values & ok
            rows.append(dict(x=xf, forras=s, szint=lv, szabad=np.mean(r[m] == 0), torlodott=np.mean(r[m] == 1),
                             lehetetlen=np.mean(r[m] == 2), felett=np.mean(ab[m]), egyezes=np.mean((r[m] == 0) == (rref[m] == 0))))
    axs[0, 0].text(p["kc"] / 2, 1240, "szabad", ha="center", fontsize=8, color="darkgreen")
    axs[0, 0].text((p["kc"] + p["kj"]) / 2, 1240, "torlódott", ha="center", fontsize=8, color="darkred")
    axs[1, 2].text((p["kj"] + kmax) / 2, 74, "k > k_j:\nlehetetlen", ha="center", va="top", fontsize=8, color="0.3")
    fig.suptitle(f"Alapdiagram-régiók, hurok {xf:g} m-re a stopvonaltól (60 s ablakok, minden sáv és szint)\n"
                 f"v_f≈{p['vf']:.0f} km/h, k_c≈{p['kc']:.0f}, k_j≈{p['kj']:.0f} jármű/km, "
                 f"q_c≈{p['qc']:.0f} jármű/h, visszafelé terjedő hullám w≈{p['w']:.0f} km/h")
    fig.tight_layout()
    fn = os.path.join(args.out, f"abra4b_alapdiagram_regiok_{int(xf)}m.png")
    fig.savefig(fn, dpi=140)
    plt.close(fig)
    return p, rows


allrows, params = [], []
for xf in (sorted(D.x.unique()) if args.all_x else [args.x]):
    p, rows = plot_x(xf)
    params.append(dict(x=xf, **p))
    allrows += rows
pd.DataFrame(params).to_csv(os.path.join(args.out, "alapdiagram_parameterek.csv"), index=False)
pd.DataFrame(allrows).to_csv(os.path.join(args.out, "alapdiagram_regiok.csv"), index=False)
print(pd.DataFrame(params).round(1).to_string(index=False))
print(pd.DataFrame(allrows).round(2).to_string(index=False))
