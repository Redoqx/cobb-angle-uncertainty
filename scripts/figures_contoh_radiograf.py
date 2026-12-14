"""Figur contoh radiograf untuk naskah diagnosis (dx-contoh).

    conda run -n skoliosis python -I scripts/figures_contoh_radiograf.py

Lengan `dasar`, seed 0, subset gabung (150 citra yang tidak dipakai melatih).
Dua citra ilustratif dipilih dengan aturan tetap. Peringkat persentil sd_mc
(s) dan galat (g) dihitung di dalam tertil keparahan; citra dengan > 5%
cuplikan di batas 90 derajat dikecualikan.
  ringan  tertil bawah, terdekat ke (s, g) = (0,75, 0,25)
  berat   tertil atas, terdekat ke (s, g) = (0,25, 0,75)
Jadi keduanya contoh khas pembalikan (sebaran besar dengan galat kecil, dan
sebaran kecil dengan galat besar), bukan kasus paling ekstrem.

Per kolom:
  atas    radiograf (dipotong ke daerah tulang belakang), garis kemiringan 17
          vertebra prediksi, pasangan acuan R dan pasangan prediksi P
  tengah  histogram sudut utama atas cuplikan Monte Carlo
  bawah   fraksi cuplikan yang maksimumnya memuat tiap vertebra

Benih mengikuti jalur naskah (rng_citra), sehingga sd_mc sama dengan naskah.
Nama berkas citra tidak dicetak. Keluaran berisi piksel radiograf AASCE, jadi
results/figur/dx-contoh.* diabaikan git (lihat .gitignore) dan dibangkitkan
ulang dengan skrip ini.
"""
from __future__ import annotations

import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from scripts.x_bersama import muat, rng_citra, vektor_kemiringan  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.data.dataset import DIR_CITRA  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

KELUAR = AKAR / "results" / "figur"
IU = np.triu_indices(17, 1)
DEG = 180.0 / np.pi
VERT = ["T%d" % i for i in range(1, 13)] + ["L%d" % i for i in range(1, 6)]
BIRU, ORANYE, HIJAU = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
    "ytick.color": TINTA2, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 6.5, "pdf.fonttype": 42})


def sudut_pasangan(v):
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    c = np.clip(u @ np.swapaxes(u, -1, -2), 0, 1)
    return np.arccos(c)[..., IU[0], IU[1]] * DEG


def cuplik_semua(d):
    """Cuplikan sudut utama dan indeks pasangan maksimum per citra."""
    out = []
    for i, rng in enumerate(rng_citra(0)):
        sg = np.abs(d["sigma"][i])
        e = rng.standard_normal((T_CUPLIKAN, 68, 2))
        kan = d["mu"][i][None] + sg[None] * e
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        utama = cobb_angles_batch(asli, float(d["tinggi"][i]))["main"]
        pas = sudut_pasangan(vektor_kemiringan(asli)).argmax(1)
        out.append((utama, pas))
    return out


def pilih(d, cup):
    acuan = d["sudut_acuan"][:, 0]
    galat = np.abs(d["sudut_pred"][:, 0] - acuan)
    sd = np.array([u.std(ddof=1) for u, _ in cup])
    jenuh = np.array([(u >= 89.5).mean() for u, _ in cup])
    t1, t2 = np.quantile(acuan, [1 / 3, 2 / 3])
    def terdekat(idx, ts, tg):
        idx = idx[jenuh[idx] <= 0.05]
        s = (rankdata(sd[idx]) - 0.5) / idx.size
        g = (rankdata(galat[idx]) - 0.5) / idx.size
        return int(idx[np.argmin((s - ts) ** 2 + (g - tg) ** 2)])
    i_r = terdekat(np.where(acuan <= t1)[0], 0.75, 0.25)
    i_b = terdekat(np.where(acuan >= t2)[0], 0.25, 0.75)
    return i_r, i_b, sd, galat


def garis_vertebra(ax, p, warna, lw, z):
    q = p.reshape(17, 4, 2)
    kiri, kanan = (q[:, 0] + q[:, 2]) / 2, (q[:, 1] + q[:, 3]) / 2
    for v in range(17):
        ax.plot([kiri[v, 0], kanan[v, 0]], [kiri[v, 1], kanan[v, 1]],
                color=warna[v], lw=lw[v], zorder=z, solid_capstyle="round")


def kolom(ax3, d, i, cup, sd, galat, judul):
    atas, tengah, bawah = ax3
    with Image.open(DIR_CITRA / str(d["nama"][i])) as im:
        citra = np.asarray(im.convert("L"))
    pred, ref = d["pred_asli"][i], d["ref_asli"][i]
    semua = np.vstack([pred, ref])
    lo, hi = semua.min(0), semua.max(0)
    lebar = hi[0] - lo[0]
    x0 = max(0, int(lo[0] - 0.3 * lebar)); x1 = min(citra.shape[1], int(hi[0] + 0.3 * lebar))
    y0 = max(0, int(lo[1] - 0.04 * (hi[1] - lo[1])))
    y1 = min(citra.shape[0], int(hi[1] + 0.04 * (hi[1] - lo[1])))
    atas.imshow(citra[y0:y1, x0:x1], cmap="gray", extent=(x0, x1, y1, y0))

    k_p = int(sudut_pasangan(vektor_kemiringan(pred)).argmax())
    k_r = int(sudut_pasangan(vektor_kemiringan(ref)).argmax())
    P = {IU[0][k_p], IU[1][k_p]}; R = {IU[0][k_r], IU[1][k_r]}
    warna = ["#ffffff"] * 17; lw = [0.6] * 17
    garis_vertebra(atas, pred, warna, lw, 2)
    # Pasangan R digambar dari landmark acuan, pasangan P dari prediksi.
    garis_vertebra(atas, ref, [HIJAU if v in R else (0, 0, 0, 0) for v in range(17)],
                   [2.2] * 17, 3)
    garis_vertebra(atas, pred, [ORANYE if v in P else (0, 0, 0, 0) for v in range(17)],
                   [1.4] * 17, 4)
    atas.plot([], [], color=HIJAU, lw=2.2, label="reference pair R")
    atas.plot([], [], color=ORANYE, lw=1.4, label="predicted pair P")
    atas.plot([], [], color=TINTA2, lw=0.8, label="predicted tilt")
    atas.set_xlim(x0, x1); atas.set_ylim(y1, y0); atas.axis("off")
    atas.set_title(judul)

    utama, pas = cup[i]
    acuan, titik = d["sudut_acuan"][i, 0], d["sudut_pred"][i, 0]
    tengah.hist(utama, bins=np.arange(0, 91, 2), color=BIRU, edgecolor="white",
                linewidth=0.4)
    tengah.axvline(acuan, color=HIJAU, lw=1.6, label="reference %.1f$^\\circ$" % acuan)
    tengah.axvline(titik, color=ORANYE, lw=1.4, ls="--",
                   label="prediction %.1f$^\\circ$" % titik)
    tengah.set_xlim(0, 90)
    tengah.set_xlabel("Sampled main angle (deg)")
    tengah.set_ylabel("Samples")
    tengah.legend(loc="best")
    ganti = (pas != k_p).mean()
    tengah.set_title("s.d. %.1f$^\\circ$, error %.1f$^\\circ$, pair switch %.0f%%"
                     % (sd[i], galat[i], 100 * ganti), fontsize=7)

    frek = np.zeros(17)
    for v in range(17):
        frek[v] = np.mean((IU[0][pas] == v) | (IU[1][pas] == v))
    x = np.arange(17)
    bawah.bar(x, frek, color=BIRU, width=0.75)
    for v in P:
        bawah.text(v, frek[v] + 0.02, "P", ha="center", color=ORANYE, fontsize=7,
                   fontweight="bold")
    for v in R:
        bawah.text(v, frek[v] + (0.12 if v in P else 0.02), "R", ha="center",
                   color=HIJAU, fontsize=7, fontweight="bold")
    bawah.set_xticks(x); bawah.set_xticklabels(VERT, rotation=90, fontsize=6)
    bawah.set_ylim(0, 1.1)
    bawah.set_ylabel("Share of samples")
    return ganti


def main():
    d = muat("dasar", 0)
    cup = cuplik_semua(d)
    i_r, i_b, sd, galat = pilih(d, cup)
    fig = plt.figure(figsize=(7.0, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.6, 1.0, 1.0], hspace=0.38, wspace=0.3)
    ax3 = None
    for j, (i, judul) in enumerate(((i_r, "(a) Mild curve"), (i_b, "(b) Severe curve"))):
        ax3 = [fig.add_subplot(gs[r, j]) for r in range(3)]
        g = kolom(ax3, d, i, cup, sd, galat, judul)
        print("%s: acuan %.1f, sd %.2f, galat %.2f, ganti %.0f%%"
              % (judul, d["sudut_acuan"][i, 0], sd[i], galat[i], 100 * g))
    h, l = ax3[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.935))
    KELUAR.mkdir(parents=True, exist_ok=True)
    for suf in (".pdf", ".png"):
        fig.savefig(KELUAR / ("dx-contoh" + suf), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("tersimpan results/figur/dx-contoh.{pdf,png} (diabaikan git)")


if __name__ == "__main__":
    main()
