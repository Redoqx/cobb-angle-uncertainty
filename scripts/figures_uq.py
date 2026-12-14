"""Gambar untuk naskah dari hasil T5-T7, label bahasa Inggris.

    python scripts/figures_uq.py

Label gambar memakai bahasa Inggris, bukan Indonesia, karena gambar yang sama
dipakai oleh kedua versi naskah. Menyiapkan dua set gambar berbeda hanya untuk
label akan membuat keduanya bisa menyimpang tanpa ada yang sadar.

Semua gambar dibangun dari `results/t5t7/seed*.json`. Tidak ada model yang
dijalankan ulang di sini, sehingga gambar di naskah dijamin berasal dari angka
yang sama dengan tabel di naskah.

Keluaran: results/figur/*.png (300 dpi) dan *.pdf (vektor, untuk LaTeX).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.eval.uq import AMBANG_KLINIS, LEBAR_PITA, subset_dekat_ambang  # noqa: E402

HASIL = AKAR / "results" / "t5t7"
KELUAR = AKAR / "results" / "figur"
NAMA_SUDUT = ("Main (PT)", "Upper (MT)", "Lower (TL)")


def muat(pola: str = "seed*.json") -> list[dict]:
    berkas = sorted(HASIL.glob(pola))
    if not berkas:
        raise SystemExit("belum ada hasil di %s" % HASIL)
    return [json.loads(b.read_text(encoding="utf-8")) for b in berkas]


def simpan(fig, nama: str) -> None:
    KELUAR.mkdir(parents=True, exist_ok=True)
    for sufiks in (".png", ".pdf"):
        fig.savefig(KELUAR / (nama + sufiks), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  tersimpan: results/figur/%s.png dan .pdf" % nama)


def gambar_kalibrasi(data: list[dict]) -> None:
    """Diagram keandalan: cakupan empiris terhadap cakupan nominal.

    Pita abu-abu adalah plus-minus satu galat baku cakupan yang berasal SEMATA
    dari ukuran set uji 50 citra. Tanpa pita itu, pembaca akan menafsirkan
    setiap simpangan kecil dari diagonal sebagai mis-kalibrasi, padahal 50
    citra tidak mampu membedakannya dari nol.
    """
    nom = np.array(data[0]["kalibrasi"]["nominal"])
    emp_n = np.array([d["kalibrasi"]["empiris"] for d in data])      # (S,T,3)
    emp_m = np.array([d["kalibrasi_mutlak"]["empiris"] for d in data])
    n_uji = data[0]["n_uji"]

    fig, sumbu = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for j, ax in enumerate(sumbu):
        se = np.sqrt(nom * (1 - nom) / n_uji)
        ax.fill_between(nom, nom - se, nom + se, color="0.85",
                        label="$\\pm$1 s.e. of %d test images" % n_uji)
        ax.plot([0.45, 1.0], [0.45, 1.0], "k--", lw=0.8, label="ideal")
        for emp, tanda, nama in ((emp_n, "o-", "normalised score"),
                                 (emp_m, "s--", "absolute score")):
            r = emp[:, :, j]
            ax.errorbar(nom, r.mean(axis=0),
                        yerr=r.std(axis=0, ddof=1) if r.shape[0] > 1 else None,
                        fmt=tanda, ms=4, lw=1.2, capsize=2, label=nama)
        ax.set_title(NAMA_SUDUT[j])
        ax.set_xlabel("nominal coverage")
        ax.grid(alpha=0.3)
    sumbu[0].set_ylabel("empirical coverage")
    sumbu[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Conformal calibration, mean over %d seeds" % len(data),
                 fontsize=10)
    simpan(fig, "kalibrasi")


def gambar_sd_vs_galat(data: list[dict]) -> None:
    """Sebar: apakah ketidakpastian dugaan menunjuk galat yang benar terjadi?"""
    sd = np.concatenate([np.array(d["per_citra"]["sd_mc"])[:, 0] for d in data])
    galat = np.concatenate([
        np.abs(np.array(d["per_citra"]["sudut_pred"])[:, 0]
               - np.array(d["per_citra"]["sudut_acuan"])[:, 0]) for d in data])
    r = spearmanr(sd, galat)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.scatter(sd, galat, s=14, alpha=0.55, edgecolor="none")
    ax.set_xlabel("predicted uncertainty, MC s.d. of main angle (deg)")
    ax.set_ylabel("absolute error of main angle (deg)")
    ax.set_title("Spearman $\\rho$ = %.3f (p = %.1e), n = %d"
                 % (r.statistic, r.pvalue, sd.size), fontsize=9)
    ax.grid(alpha=0.3)
    simpan(fig, "sd-vs-galat")


def gambar_subset(data: list[dict]) -> None:
    """Lebar interval 95% pada citra dekat-ambang vs jauh dari ambang.

    Inilah gambar yang menjawab pertanyaan inti O4: apakah ketidakpastian
    yang dilaporkan naik justru di tempat keputusan klinisnya berubah.
    """
    dekat, jauh = [], []
    for d in data:
        acuan = np.array(d["per_citra"]["sudut_acuan"])[:, 0]
        lebar = (np.array(d["per_citra"]["atas_95"])[:, 0]
                 - np.array(d["per_citra"]["bawah_95"])[:, 0])
        m = subset_dekat_ambang(acuan)
        dekat.append(lebar[m["gabungan"]])
        jauh.append(lebar[m["jauh"]])
    dekat, jauh = np.concatenate(dekat), np.concatenate(jauh)

    fig, (kiri, kanan) = plt.subplots(1, 2, figsize=(9, 3.6))
    kiri.boxplot([dekat, jauh], tick_labels=[
        "within %g$^\\circ$ of\na decision threshold" % LEBAR_PITA,
        "elsewhere"], widths=0.5)
    kiri.set_ylabel("width of 95% interval, main angle (deg)")
    kiri.set_title("n = %d vs %d image-seed pairs" % (dekat.size, jauh.size),
                   fontsize=9)
    kiri.grid(alpha=0.3, axis="y")

    acuan = np.concatenate([np.array(d["per_citra"]["sudut_acuan"])[:, 0]
                            for d in data])
    lebar = np.concatenate([(np.array(d["per_citra"]["atas_95"])[:, 0]
                             - np.array(d["per_citra"]["bawah_95"])[:, 0])
                            for d in data])
    kanan.scatter(acuan, lebar, s=14, alpha=0.55, edgecolor="none")
    for t in AMBANG_KLINIS:
        kanan.axvline(t, color="crimson", ls=":", lw=1.0)
        kanan.text(t, kanan.get_ylim()[1], " %g$^\\circ$" % t, color="crimson",
                   fontsize=7, va="top")
    kanan.set_xlabel("reference main Cobb angle (deg)")
    kanan.set_ylabel("width of 95% interval (deg)")
    kanan.grid(alpha=0.3)
    fig.suptitle("Interval width near clinical decision thresholds",
                 fontsize=10)
    simpan(fig, "lebar-subset")


def gambar_cabang(data: list[dict]) -> None:
    """Seberapa sering pemilihan cabang C/S goyah di bawah derau landmark."""
    frac = np.concatenate([np.array(d["per_citra"]["frac_cabang_beda"])
                           for d in data])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.hist(frac, bins=np.linspace(0, 1, 21), color="steelblue",
            edgecolor="white")
    ax.set_xlabel("fraction of MC samples that switch curve-type branch")
    ax.set_ylabel("image-seed pairs")
    ax.set_title("Branch instability of the official angle definition\n"
                 "(%.0f%% of pairs above 5%%)"
                 % (100.0 * (frac > 0.05).mean()), fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    simpan(fig, "cabang-goyah")


def main() -> None:
    data = muat()
    print("memakai %d berkas hasil, seed %s"
          % (len(data), [d["seed"] for d in data]))
    gambar_kalibrasi(data)
    gambar_sd_vs_galat(data)
    gambar_subset(data)
    gambar_cabang(data)
    if len(data) < 5:
        print("PERINGATAN: baru %d seed; gambar belum final." % len(data))


if __name__ == "__main__":
    main()
