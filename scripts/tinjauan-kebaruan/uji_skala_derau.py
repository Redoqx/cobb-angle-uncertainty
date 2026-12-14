"""Uji penentu Bagian IV-E (15 Nov 2026).

`uji_plafon.py` menunjukkan jepitan 90 derajat berperan, dan `uji_ukuran.py`
menunjukkan rancangan derau px TETAP punya perancu ukuran. Keduanya bercampur
di sana. Skrip ini memisahkannya: tiga rancangan derau, masing-masing diukur
dua cara.

Rancangan derau (sd per koordinat landmark):
  A. px tetap           sd = k                    <- rancangan mekanisme_pembalikan.py
  B. skala endplate     sd = k * L_i / median(L)   <- derau SUDUT per vertebra setara
  C. skala tinggi citra sd = k * H_i / median(H)

Cara ukur sudut utama:
  kode resmi    `cobb_angles_batch`, yakni arccos(clip(cos, 0, 1)) -> [0, 90]
  tak terlipat  maks |alpha_i - alpha_j| dari atan2, tanpa batas

Rancangan B adalah yang relevan: ia menyetarakan derau sudut per vertebra
antar citra, jadi ia membuang perancu ukuran/resolusi. Galat landmark kelima
lengan nyata di `tab:dose-arms` adalah 56,53-62,48 px, jadi baris k = 56-62
adalah titik kerja; baris 20-40 px ada untuk memperlihatkan pergantian tanda.

Dijalankan: conda run -n skoliosis python scripts/tinjauan-kebaruan/uji_skala_derau.py
Seed 20261115, T = 400 cuplikan per citra. Hasil tercatat di
docs/tinjauan-kebaruan-2026-11-09.md Bagian 11.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import src.runtime  # noqa: F401,E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.data.dataset import DatasetCobb  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402

DEG = 180.0 / np.pi
T = 400


def ukur(pts, tinggi):
    """pts (B,68,2) -> (sudut utama kode resmi, sudut utama tak terlipat)."""
    kode = cobb_angles_batch(pts, tinggi)["main"]
    q = pts.reshape(-1, 17, 4, 2)
    v = (q[:, :, 1] + q[:, :, 3]) / 2 - (q[:, :, 0] + q[:, :, 2]) / 2
    a = np.arctan2(v[:, :, 1], v[:, :, 0]) * DEG
    return kode, np.abs(a[:, :, None] - a[:, None, :]).max(axis=(1, 2))


def muat():
    ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
    titik, L, H, acuan = [], [], [], []
    for t in range(len(ds)):
        p = np.asarray(ds[t]["titik_asli"], np.float64)
        q = p.reshape(17, 4, 2)
        v = (q[:, 1] + q[:, 3]) / 2 - (q[:, 0] + q[:, 2]) / 2
        titik.append(p)
        L.append(np.median(np.linalg.norm(v, axis=1)))
        H.append(p[:, 1].max())
        acuan.append(ukur(p[None], np.array([H[-1]]))[0][0])
    return titik, np.asarray(L), np.asarray(H), np.asarray(acuan)


def main():
    rng = np.random.default_rng(20261115)
    titik, L, H, acuan = muat()
    Lm, Hm = np.median(L), np.median(H)
    print("n = %d   sudut acuan median %.2f deg   L median %.1f px   H median %.0f px"
          % (len(titik), np.median(acuan), Lm, Hm))
    print("galat landmark lengan nyata: 56,53-62,48 px (tab:dose-arms)\n")

    rancangan = {
        "A px tetap": lambda i, k: k,
        "B skala endplate": lambda i, k: k * L[i] / Lm,
        "C skala tinggi citra": lambda i, k: k * H[i] / Hm,
    }
    for nama, skala in rancangan.items():
        print("=== %s ===" % nama)
        print("%7s | %-25s | %-25s | %s"
              % ("k", "KODE RESMI (jepit 90)", "TAK TERLIPAT", "saturasi"))
        for k in [20, 40, 56, 60, 62, 80]:
            sk, su, sat = [], [], []
            for i, p in enumerate(titik):
                s = p[None] + rng.normal(0.0, skala(i, k), (T,) + p.shape)
                kk, uu = ukur(s, np.full(T, H[i]))
                sk.append(kk.std(ddof=1))
                su.append(uu.std(ddof=1))
                sat.append((kk >= 89.0).mean())
            sk, su = np.asarray(sk), np.asarray(su)
            r1, r2 = spearmanr(acuan, sk), spearmanr(acuan, su)
            print("%5d px | %+7.3f p=%.1e sd=%5.2f | %+7.3f p=%.1e sd=%5.2f | %5.1f%%"
                  % (k, r1.statistic, r1.pvalue, np.median(sk),
                     r2.statistic, r2.pvalue, np.median(su), 100 * np.mean(sat)))
        print()


if __name__ == "__main__":
    main()
