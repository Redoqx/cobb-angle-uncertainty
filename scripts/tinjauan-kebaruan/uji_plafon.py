"""Apakah pembalikan itu geometri arccos, atau jepitan cos>=0 pada kode resmi?

Simulasi yang sama dengan mekanisme_pembalikan.py, tetapi sudut utama dihitung
DUA KALI per cuplikan:
  (a) rumus resmi  : arccos(clip(|cos|, 0, 1))  -> terkurung [0, 90]
  (b) tak terlipat : max pasangan |alpha_i - alpha_j| dari atan2, tak terbatas
Kalau pembalikan hilang pada (b), sebabnya jepitan, bukan pengondisian arccos.
"""
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
import src.runtime  # noqa
import numpy as np
from scipy.stats import spearmanr
from src.data.dataset import DatasetCobb
from scripts.train_baseline import tinggi_citra

DEG = 180.0 / np.pi


def kemiringan(pts):
    q = pts.reshape(-1, 17, 4, 2)
    kiri = (q[:, :, 0] + q[:, :, 2]) / 2
    kanan = (q[:, :, 1] + q[:, :, 3]) / 2
    v = kanan - kiri                                  # (B,17,2)
    return np.arctan2(v[:, :, 1], v[:, :, 0]) * DEG   # (B,17) derajat


def utama_dua_cara(pts):
    """pts (B,68,2) -> (resmi, tak_terlipat) masing-masing (B,)."""
    a = kemiringan(pts)
    d = a[:, :, None] - a[:, None, :]
    takterlipat = np.abs(d).max(axis=(1, 2))
    # rumus resmi: lipat ke [0,180) lalu jepit di 90
    lip = np.abs(d) % 360.0
    lip = np.minimum(lip, 360.0 - lip)                # [0,180]
    resmi = np.minimum(lip, 180.0 - lip)              # [0,90]  <- jepitan cos>=0
    resmi = resmi.max(axis=(1, 2))
    return resmi, takterlipat


rng = np.random.default_rng(20261102)
ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
titik, acuan = [], []
for t in range(len(ds)):
    b = ds[t]
    p = np.asarray(b["titik_asli"], np.float64)
    titik.append(p)
    acuan.append(utama_dua_cara(p[None])[0][0])
acuan = np.asarray(acuan)
print("n citra =", len(titik), " sudut acuan median %.2f  maks %.2f" % (np.median(acuan), acuan.max()))
print()
print("%7s | %-26s | %-26s | %s" % ("derau", "RUMUS RESMI (jepit 90)", "TAK TERLIPAT (tanpa jepit)", "frac>=89"))
print("%7s | %8s %8s %8s | %8s %8s %8s |" % ("", "rho", "p", "sd med", "rho", "p", "sd med"))
print("-" * 104)
for d in [10, 20, 30, 40, 50, 60, 80]:
    sr, su, fr = [], [], []
    for p in titik:
        s = p[None] + rng.normal(0.0, d, (400,) + p.shape)
        r, u = utama_dua_cara(s)
        sr.append(r.std(ddof=1)); su.append(u.std(ddof=1)); fr.append((r >= 89.0).mean())
    sr = np.asarray(sr); su = np.asarray(su)
    a1 = spearmanr(acuan, sr); a2 = spearmanr(acuan, su)
    print("%5d px | %+8.3f %8.1e %8.2f | %+8.3f %8.1e %8.2f | %6.1f%%"
          % (d, a1.statistic, a1.pvalue, np.median(sr),
             a2.statistic, a2.pvalue, np.median(su), 100 * np.mean(fr)))
