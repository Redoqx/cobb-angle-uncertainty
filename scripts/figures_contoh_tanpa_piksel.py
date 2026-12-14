"""Gambar contoh naskah DAJ tanpa piksel radiograf (dx-k1-contoh).

    conda run -n skoliosis python scripts/figures_contoh_tanpa_piksel.py

Kasus dan aturan pilihnya sama dengan figures_contoh_k1.py (jaringan acuan putaran pertama,
seed 0). Yang digambar hanya keluaran jaringan: landmark PREDIKSI, sudut hasil cuplikan, dan
vertebra pemaksimum. Dari AASCE hanya dipakai sudut acuan kedua kasus, yang juga disebut di
teks; citra, landmark acuan, dan nama berkas tidak ditampilkan. Aman di-commit.
"""
from __future__ import annotations
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
from scripts.figures_contoh_k1 import G, muat  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def kasus(ax, d, i, cup, sd, galat, judul):
    tulang, hist, batang = ax
    p = d["pred_asli"][i]; p = (p - p.min(0)) / np.ptp(p[:, 1])          # tinggi = 1, tanpa satuan
    k = int(G.sudut_pasangan(G.vektor_kemiringan(d["pred_asli"][i])).argmax())
    P = {int(G.IU[0][k]), int(G.IU[1][k])}
    for v, q in enumerate(p.reshape(17, 4, 2)):
        w = G.ORANYE if v in P else G.TINTA2
        kotak = q[[0, 1, 3, 2, 0]]
        tulang.plot(kotak[:, 0], kotak[:, 1], color=w, lw=1.4 if v in P else .7)
        if v in P:
            tulang.annotate(G.VERT[v], (q[:, 0].max() + .02, q[:, 1].mean()), color=w, fontsize=7, va="center")
    tulang.set_aspect("equal"); tulang.invert_yaxis(); tulang.axis("off")
    x0 = p[:, 0].min() - .02; tulang.set_xlim(x0, x0 + .42); tulang.set_anchor("W")   # skala sama di kedua panel
    tulang.set_title(judul, loc="left", pad=24)

    utama, pas = cup[i]; ac, yh = d["sudut_acuan"][i, 0], d["sudut_pred"][i, 0]
    hist.hist(utama, bins=np.arange(0, 91, 2), color=G.BIRU, edgecolor="white", linewidth=.4)
    hist.axvline(ac, color=G.HIJAU, lw=1.6, label="reference %.1f°" % ac)
    hist.axvline(yh, color=G.ORANYE, lw=1.4, ls="--", label="prediction %.1f°" % yh)
    hist.set_xlim(0, 90); hist.set_xlabel("sampled main angle (°)"); hist.set_ylabel("samples")
    hist.legend(loc="lower right", bbox_to_anchor=(1.04, .98), ncol=2, handlelength=1.1, handletextpad=.4, columnspacing=.8, fontsize=6)

    frek = [np.mean((G.IU[0][pas] == v) | (G.IU[1][pas] == v)) for v in range(17)]
    batang.bar(range(17), frek, color=[G.ORANYE if v in P else G.BIRU for v in range(17)], width=.75)
    batang.set_xticks(range(17)); batang.set_xticklabels(G.VERT, rotation=90, fontsize=6)
    batang.set_ylim(0, 1); batang.set_yticks((0, .5, 1)); batang.set_ylabel("share of samples")
    print("%s: acuan %.1f, prediksi %.1f, sd %.1f, galat %.1f, ganti %.0f%%" % (judul, ac, yh, sd[i], galat[i], 100 * (pas != k).mean()))


if __name__ == "__main__":
    d = muat(); cup = G.cuplik_semua(d); i_r, i_b, sd, galat = G.pilih(d, cup)
    fig = plt.figure(figsize=(7.16, 3.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.3, 1.75, 1.3, 1.75], hspace=.6, wspace=.36)
    for c, (i, j) in enumerate(((i_r, "(a) Mild curve"), (i_b, "(b) Severe curve"))):
        kasus([fig.add_subplot(gs[:, 2 * c]), fig.add_subplot(gs[0, 2 * c + 1]), fig.add_subplot(gs[1, 2 * c + 1])], d, i, cup, sd, galat, j)
    for suf in (".pdf", ".png"):
        fig.savefig(G.KELUAR / ("dx-k1-contoh" + suf), dpi=300, bbox_inches="tight")
    plt.close(fig)
