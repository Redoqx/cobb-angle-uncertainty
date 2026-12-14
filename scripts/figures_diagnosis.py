"""Figur naskah diagnosis, hanya dari JSON hasil (tidak ada angka baru).

    conda run -n skoliosis python -I scripts/figures_diagnosis.py

Keluaran di results/figur/:
  dx-skala.{pdf,png}      E1 tanpa sumbu ganda: rho galat, rho keparahan, fraksi di batas
  dx-rantai.{pdf,png}     rho tiap sambungan rantai per lengan, dengan plafon kalibrasi sempurna
  dx-mekanisme.{pdf,png}  tertil keparahan: sd_mc, sd pasangan tetap, laju ganti,
                          fraksi tiga vertebra paling berderau, galat
Palet kategoris 5 slot tervalidasi (skill dataviz); bentuk penanda berbeda per
lengan sebagai penyandian kedua (kontras warna kuning/aqua/magenta < 3:1).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AKAR = Path(__file__).resolve().parents[1]
R = AKAR / "results"
KELUAR = R / "figur"
LENGAN = ("dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble")
NAMA = {"dasar": "MobileNet hetero (ref.)", "plafon": "MobileNet hetero, capped",
        "p-resnet": "ResNet-50 hetero", "m-dropout": "MC dropout", "m-ensemble": "Deep ensemble"}
WARNA = dict(zip(LENGAN, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))
PENANDA = dict(zip(LENGAN, ("o", "s", "D", "^", "v")))
TINTA, TINTA2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
    "ytick.color": TINTA2, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42})


def j(nama):
    return json.loads((R / nama).read_text())


def simpan(fig, nama):
    KELUAR.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".png"):
        fig.savefig(KELUAR / (nama + suf), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("tersimpan results/figur/%s.{pdf,png}" % nama)


def gbr_skala():
    d = j("e1-skala-sigma.json")["lengan"]["dasar"]
    k = [r["k"] for r in d]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), sharex=True,
                           gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for a, kunci, kunci_tb, judul, lab in (
            (ax[0], ("rho_galat", "utama"), "rho_galat_tanpa_batas_utama",
             "(a) Spread vs. angle error", r"Spearman $\rho$"),
            (ax[1], ("rho_acuan_utama",), "rho_acuan_tanpa_batas_utama",
             "(b) Spread vs. severity", r"Spearman $\rho$")):
        v = [r[kunci[0]][kunci[1]] if len(kunci) == 2 else r[kunci[0]] for r in d]
        a.fill_between(k, [x["ci95"][0] for x in v], [x["ci95"][1] for x in v],
                       color=WARNA["dasar"], alpha=0.15, lw=0)
        a.plot(k, [x["T"] for x in v], "-o", color=WARNA["dasar"], lw=2, ms=4,
               label="official (cosine clipped)")
        a.plot(k, [r[kunci_tb]["T"] for r in d], "--s", color=TINTA2, lw=1.5, ms=4,
               label="unbounded")
        a.axhline(0, color=GRID, lw=0.8, zorder=0)
        a.set_ylim(-0.75, 0.4); a.set_title(judul, loc="left"); a.set_ylabel(lab)
        a.set_xlabel(r"sampling scale $k$ ($\hat\sigma\times k$)")
    ax[0].axhline(0.3, color=TINTA2, lw=0.8, ls=":")
    ax[0].text(2.0, 0.32, r"$\rho=0.3$", ha="right", va="bottom", color=TINTA2, fontsize=6.5)
    ax[0].legend(loc="lower left")
    pf = [100 * r["frac_plafon89_utama"] for r in d]
    ax[2].bar(k, pf, width=0.16, color=WARNA["dasar"], alpha=0.8)
    for x, y in zip(k, pf):
        if x in (0.25, 1.0, 2.0):
            ax[2].text(x, y + 1, "%.1f" % y, ha="center", va="bottom", fontsize=6.5, color=TINTA)
    ax[2].set_ylim(0, 35); ax[2].set_ylabel(r"samples $\geq 89^\circ$ (%)")
    ax[2].set_title("(c) Samples at the bound", loc="left")
    ax[2].set_xlabel(r"sampling scale $k$")
    for a in ax:
        a.axvline(1.0, color=GRID, lw=0.8, ls="--", zorder=0)
    fig.tight_layout()
    simpan(fig, "dx-skala")


def gbr_rantai():
    x1, x1b, x2 = j("x1-kontrol-oracle.json")["lengan"], j("x1b-plafon-peringkat.json")["lengan"], \
        j("x2-mata-rantai-orientasi.json")["lengan"]
    x4, x5 = j("x4-ulang-n150.json")["lengan"], j("x5-skor-alternatif.json")["lengan"]
    baris = [  # (label, fungsi -> (rho, plafon atau None))
        (r"$\hat\sigma$ $\to$ landmark position error",
         lambda l: (x2[l]["gabung"]["d_posisi_gabung_s_vs_eps"]["T"], None)),
        (r"position error $\to$ tilt error",
         lambda l: (x2[l]["gabung"]["e_eps_vs_abs_delta_gabung"]["T"], None)),
        (r"$\hat\sigma_\perp$ (tilt s.d.) $\to$ tilt error, per vertebra",
         lambda l: (x2[l]["gabung"]["a_gabung_tau_vs_abs_delta"]["T"],
                    x2[l]["gabung"]["f_plafon_a"]["rerata"])),
        (r"propagated $\hat\sigma$ $\to$ angle error, fixed pair",
         lambda l: (x1b[l]["gabung"]["tetap"]["rho_hat"]["T"],
                    x1b[l]["gabung"]["plafon_kalibrasi_sempurna_sd_tetap_hat"]["rerata"])),
        (r"oracle $|e|$ $\to$ angle error, fixed pair",
         lambda l: (x1b[l]["gabung"]["tetap"]["rho_oracle_8titik"]["T"],
                    x1b[l]["gabung"]["tetap"]["plafon_oracle_8titik"]["rerata"])),
        (r"oracle $|e|$ $\to$ official Cobb angle error",
         lambda l: (x1[l]["gabung"]["oracle_iso"]["rho_galat_utama"]["T"], None)),
        (r"propagated $\hat\sigma$ $\to$ official Cobb angle error",
         lambda l: (x4[l]["gabung"]["utama"]["rho_sd_galat"]["T"],
                    x4[l]["gabung"]["utama"]["plafon"])),
        (r"predicted angle $\hat y$ $\to$ official Cobb angle error",
         lambda l: (x5[l]["peringkat"]["gabung"]["keparahan"]["T"], None)),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    n = len(baris)
    for i, (lab, f) in enumerate(baris):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f1f0ed", lw=0, zorder=0)
        for o, l in enumerate(LENGAN):
            r, p = f(l)
            yy = y + (o - 2) * 0.13
            ax.plot(r, yy, PENANDA[l], color=WARNA[l], ms=5, mec="white", mew=0.6, zorder=3,
                    label=NAMA[l] if i == 0 else None)
            if p is not None:
                ax.plot([p, p], [yy - 0.05, yy + 0.05], color=TINTA2, lw=1.2, zorder=2)
    ax.plot([], [], "|", color=TINTA2, ms=7, mew=1.2, label="ceiling (perfectly calibrated)")
    ax.axvline(0, color=TINTA2, lw=0.8, zorder=1)
    ax.set_yticks(range(n)); ax.set_yticklabels([b[0] for b in baris][::-1])
    ax.set_xlabel(r"Spearman $\rho$, 150 images not used for training (mean of 5 seeds)")
    ax.set_xlim(-0.32, 0.5); ax.set_ylim(-0.6, n - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=3)
    fig.tight_layout()
    simpan(fig, "dx-rantai")


def gbr_mekanisme():
    x3, x3b = j("x3-mekanisme-pembalikan.json")["lengan"], j("x3b-seleksi-derau.json")["lengan"]
    ter = ("ringan", "sedang", "berat")
    xs = np.arange(3)
    panel = [
        ("(a) s.d., official\nangle (°)", lambda l, t: x3[l]["gabung"]["tertil"][t]["sd_mc"], (0, 16)),
        ("(b) s.d., fixed\npair (°)", lambda l, t: x3[l]["gabung"]["tertil"][t]["sd_tetap"], (0, 16)),
        ("(c) samples that\nchange pair", lambda l, t: 100 * x3[l]["gabung"]["tertil"][t]["ganti"], (60, 100)),
        ("(d) pair holds a top-3\nnoisiest vertebra", lambda l, t: 100 * x3b[l]["1.0"]["tertil"][t]["frac_top3"], (0, 100)),
        ("(e) |error|, official\nangle (°)", lambda l, t: x3[l]["gabung"]["tertil"][t]["galat"], (0, 12)),
    ]
    fig, ax = plt.subplots(1, 5, figsize=(7.16, 2.2), sharex=True)
    for a, (judul, f, yl) in zip(ax, panel):
        for l in LENGAN:
            a.plot(xs, [f(l, t) for t in ter], "-" + PENANDA[l], color=WARNA[l], lw=2, ms=4,
                   mec="white", mew=0.5, label=NAMA[l])
        a.set_title(judul, loc="left", fontsize=7)
        a.set_ylim(*yl); a.set_xticks(xs); a.set_xticklabels(("mild", "mod.", "sev."))
        a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)
    ax[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax[3].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax[3].axhline(100 * (1 - 91 / 136), color=TINTA2, lw=0.8, ls=":")
    ax[3].text(2.05, 100 * (1 - 91 / 136) + 2, "chance", ha="right", va="bottom", fontsize=6, color=TINTA2)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    simpan(fig, "dx-mekanisme")


if __name__ == "__main__":
    gbr_skala()
    gbr_rantai()
    gbr_mekanisme()
