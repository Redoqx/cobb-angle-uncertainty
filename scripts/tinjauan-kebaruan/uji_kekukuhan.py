"""Kekukuhan rancangan B dari `uji_skala_derau.py` (15 Nov 2026).

Tiga pertanyaan:
  1. Seberapa lebar CI bootstrap atas rho? (n = 50 citra, jadi rho tunggal
     tidak cukup untuk menyatakan "ada" atau "tidak ada" efek tersisa.)
  2. Apakah pembalikan pada kode resmi hilang bila hanya citra yang nyaris
     tidak tersaturasi dipakai? Kalau ya, plafon 90 derajat memang sebabnya.
  3. Apakah plafon menekan varians citra berat, dan lipatan di 0 menaikkan
     varians citra lurus -- yakni dua ujung rentang terbatas [0, 90]?

T = 2000 cuplikan per citra, seed 20261115. Hasil di
docs/tinjauan-kebaruan-2026-11-09.md Bagian 11.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import src.runtime  # noqa: F401,E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from scripts.tinjauan_kebaruan_bersama import muat, ukur  # noqa: E402

T = 2000


def main():
    rng = np.random.default_rng(20261115)
    titik, L, H, acuan = muat()
    Lm = np.median(L)
    for k in [20, 30, 56, 60]:
        sk, su, sat = [], [], []
        for i, p in enumerate(titik):
            s = p[None] + rng.normal(0.0, k * L[i] / Lm, (T,) + p.shape)
            kk, uu = ukur(s, np.full(T, H[i]))
            sk.append(kk.std(ddof=1))
            su.append(uu.std(ddof=1))
            sat.append((kk >= 89.0).mean())
        sk, su, sat = np.asarray(sk), np.asarray(su), np.asarray(sat)
        print("=== rancangan B, k = %d px (T = %d) ===" % (k, T))
        for nama, y in [("kode resmi", sk), ("tak terlipat", su)]:
            r = spearmanr(acuan, y)
            bs = []
            for _ in range(4000):
                j = rng.integers(0, len(acuan), len(acuan))
                if len(np.unique(acuan[j])) > 3:
                    bs.append(spearmanr(acuan[j], y[j]).statistic)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print("  rho(%-13s) = %+.3f  p = %.1e  CI95 [%+.3f, %+.3f]"
                  % (nama, r.statistic, r.pvalue, lo, hi))
        print("  saturasi: median %.1f%%  rentang %.1f-%.1f%%"
              % (100 * np.median(sat), 100 * sat.min(), 100 * sat.max()))
        m = sat < 0.05
        print("  citra dengan saturasi < 5%%: n = %d" % m.sum())
        if m.sum() > 5:
            r = spearmanr(acuan[m], sk[m])
            print("    rho kode resmi pada subset itu = %+.3f  p = %.3f"
                  " (sudut acuan %.1f-%.1f)"
                  % (r.statistic, r.pvalue, acuan[m].min(), acuan[m].max()))
        urut = np.argsort(acuan)
        print("    sd kode resmi: 10 citra terlurus %.2f lawan 10 terberat %.2f"
              "   (tak terlipat %.2f lawan %.2f)"
              % (np.median(sk[urut[:10]]), np.median(sk[urut[-10:]]),
                 np.median(su[urut[:10]]), np.median(su[urut[-10:]])))
        print()


if __name__ == "__main__":
    main()
