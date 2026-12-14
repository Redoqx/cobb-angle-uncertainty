"""Figur E1: respons korelasi terhadap skala pencuplikan k (lengan acuan).

    conda run -n skoliosis python -I scripts/figures_e1.py

Dibaca dari results/e1-skala-sigma.json saja; tidak ada angka baru. Panel
kiri: rho(sd, galat sudut utama), resmi dan tanpa batas, dengan CI bootstrap
citra 95% untuk versi resmi. Panel kanan: rho(sd, sudut acuan) resmi dan
tanpa batas, serta fraksi cuplikan >= 89 derajat pada sumbu kedua.
Keluaran: results/figur/e1-skala-sigma.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AKAR = Path(__file__).resolve().parents[1]
KELUAR = AKAR / "results" / "figur"


def main() -> None:
    d = json.loads((AKAR / "results" / "e1-skala-sigma.json").read_text())["lengan"]["dasar"]
    k = [r["k"] for r in d]
    g = [r["rho_galat"]["utama"] for r in d]
    gt = [r["rho_galat_tanpa_batas_utama"]["T"] for r in d]
    a = [r["rho_acuan_utama"] for r in d]
    at = [r["rho_acuan_tanpa_batas_utama"]["T"] for r in d]
    pf = [100 * r["frac_plafon89_utama"] for r in d]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), sharex=True)
    ax1.fill_between(k, [x["ci95"][0] for x in g], [x["ci95"][1] for x in g],
                     color="0.85", lw=0)
    ax1.plot(k, [x["T"] for x in g], "o-", color="black", ms=3.5, label="official (clipped)")
    ax1.plot(k, gt, "s--", color="0.45", ms=3.5, label="unbounded")
    ax1.axhline(0, color="0.6", lw=0.6)
    ax1.axhline(0.3, color="0.6", lw=0.6, ls=":")
    ax1.set_ylim(-0.75, 0.4)
    ax1.set_xlabel(r"sampling scale $k$ ($\hat\sigma \times k$)")
    ax1.set_ylabel(r"Spearman $\rho$(spread, angle error)")
    ax1.set_title("Ranking of error", fontsize=9)
    ax1.legend(fontsize=7, frameon=False, loc="lower left")

    ax2.fill_between(k, [x["ci95"][0] for x in a], [x["ci95"][1] for x in a],
                     color="0.85", lw=0)
    ax2.plot(k, [x["T"] for x in a], "o-", color="black", ms=3.5, label="official (clipped)")
    ax2.plot(k, at, "s--", color="0.45", ms=3.5, label="unbounded")
    ax2.axhline(0, color="0.6", lw=0.6)
    ax2.set_ylim(-0.75, 0.4)
    ax2.set_xlabel(r"sampling scale $k$")
    ax2.set_ylabel(r"Spearman $\rho$(spread, reference angle)")
    ax2.set_title("Reversal against severity", fontsize=9)
    ax3 = ax2.twinx()
    ax3.bar(k, pf, width=0.12, color="tab:orange", alpha=0.35, label=r"samples $\geq 89^\circ$")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel(r"samples at bound (\%)".replace("\\%", "%"))
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
    for ax in (ax1, ax2):
        ax.axvline(1.0, color="0.75", lw=0.6, ls="--")
    fig.tight_layout()
    KELUAR.mkdir(parents=True, exist_ok=True)
    for suf in (".png", ".pdf"):
        fig.savefig(KELUAR / ("e1-skala-sigma" + suf), dpi=300, bbox_inches="tight")
    print("tersimpan: results/figur/e1-skala-sigma.png dan .pdf")


if __name__ == "__main__":
    main()
