"""Derau px TETAP pada citra yang ukuran vertebranya berbeda-beda.
Kalau ukuran vertebra berkorelasi dengan keparahan, sebagian pembalikan
adalah efek UKURAN (sumbu Chayer), bukan efek keparahan.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import src.runtime  # noqa
import numpy as np
from scipy.stats import spearmanr
from src.data.dataset import DatasetCobb

DEG = 180.0 / np.pi
ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
acuan, lebar_ep, tinggi_v = [], [], []
for t in range(len(ds)):
    p = np.asarray(ds[t]["titik_asli"], np.float64)
    q = p.reshape(17, 4, 2)
    kiri = (q[:, 0] + q[:, 2]) / 2
    kanan = (q[:, 1] + q[:, 3]) / 2
    v = kanan - kiri
    a = np.arctan2(v[:, 1], v[:, 0]) * DEG
    d = np.abs(a[:, None] - a[None, :])
    acuan.append(d.max())
    # panjang endplate = tuas yang mengubah derau posisi menjadi derau sudut
    lebar_ep.append(np.median(np.linalg.norm(v, axis=1)))
    mid = q.mean(axis=1)
    tinggi_v.append(np.median(np.abs(np.diff(mid[:, 1]))))
acuan = np.asarray(acuan); lebar_ep = np.asarray(lebar_ep); tinggi_v = np.asarray(tinggi_v)

print("panjang endplate (px): median %.1f  rentang %.1f-%.1f" % (np.median(lebar_ep), lebar_ep.min(), lebar_ep.max()))
print("tinggi vertebra (px) : median %.1f  rentang %.1f-%.1f" % (np.median(tinggi_v), tinggi_v.min(), tinggi_v.max()))
print()
for nama, x in [("panjang endplate", lebar_ep), ("tinggi vertebra", tinggi_v)]:
    r = spearmanr(acuan, x)
    print("rho(sudut acuan, %s) = %+.3f  p = %.4f" % (nama, r.statistic, r.pvalue))
print()
print("Derau sudut per vertebra yang DIAKIBATKAN derau posisi 40 px:")
print("  ~ 40/panjang_endplate rad. Pada endplate terpendek vs terpanjang:")
for q in [5, 50, 95]:
    L = np.percentile(lebar_ep, q)
    print("    persentil %2d: L = %6.1f px -> %.2f derajat per vertebra" % (q, L, np.degrees(40.0 / L)))
