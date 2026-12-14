"""K1c -- kurva dosis pada prediksi K1 seed 0 (EKSPLORATIF, dibuat sesudah K1 terlihat).

Pertanyaan: mengapa sd dengan sigma konstan naik bersama keparahan di K1 (dosis
rerata sigma) tetapi turun di X1 (dosis RMS)? Pola: 'sigma' (sigma-hat) dan
'konstan' (RMS sigma-hat kalibrasi lipatan), skala k; sudut resmi dan tanpa batas
90 derajat (maks |beda arah| antar vertebra, cuplikan sama). Keluaran results/k1c-dosis.json.
"""
from __future__ import annotations
import json
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from scripts.k1_cache import KE  # noqa: E402
from scripts.k1_ukur import SUDUT  # noqa: E402
from scripts.k2_kebenaran_diketahui import sp  # noqa: E402
from scripts.x_bersama import vektor_kemiringan  # noqa: E402
from src.data import transforms as T  # noqa: E402
import numpy as np  # noqa: E402


def _hasil():
    from scripts.k1_cache import HASIL
    HASIL.mkdir(parents=True, exist_ok=True)
    return HASIL
from scipy.stats import spearmanr  # noqa: E402

L = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]
KS = [0.25, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]
N = 500


def satu(t):
    l, f = t
    c = np.load(KE / ("%s-seed0-k%d.npz" % (l, f)))
    rms = np.sqrt((c["kalibrasi_sigma"] ** 2).mean()); rer = np.abs(c["kalibrasi_sigma"]).mean()
    n = len(c["uji_nama"]); o = {}
    for p in ("sigma", "konstan"):
        for k in KS:
            o[p, k] = np.zeros((3, n))
    for i in range(n):
        rng = np.random.default_rng([5, L.index(l), f, i]); eps = rng.standard_normal((N, 68, 2))
        M = np.asarray(c["uji_balik"][i])[:, :2]; p0 = T.terapkan_titik(c["uji_balik"][i], c["uji_mu"][i])
        for p, s in (("sigma", np.abs(c["uji_sigma"][i])), ("konstan", rms)):
            for k in KS:
                v = vektor_kemiringan(p0[None] + (k * s * eps) @ M.T)
                m = sp(v).max(1); al = np.unwrap(np.arctan2(v[..., 1], v[..., 0]), axis=-1) * 180 / np.pi
                o[p, k][:, i] = m.std(ddof=1), (al.max(1) - al.min(1)).std(ddof=1), (m >= 89).mean()
    # cache publik tidak memuat acuan; sudutnya dibaca dari data lokal, sama seperti k1_ukur.py
    ac = (c["uji_sudut_acuan"][:, 0] if "uji_sudut_acuan" in c else np.array([SUDUT()[str(nm)] for nm in c["uji_nama"]])).astype(float)
    return l, f, o, ac, np.abs(c["uji_sudut_pred"][:, 0] - ac), float(rms), float(rer)


def main():
    with Pool(20) as p:
        R = p.map(satu, [(l, f) for l in L for f in range(5)], chunksize=1)
    D = {(l, f): x for l, f, *x in R}; out = {}
    for l in L:
        w = [len(D[l, f][1]) for f in range(5)]
        a = lambda fn: round(float(np.average([fn(*D[l, f][:3]) for f in range(5)], weights=w)), 3)  # noqa: E731
        out[l] = {"rms_sigma": round(float(np.mean([D[l, f][3] for f in range(5)])), 2), "rerata_sigma": round(float(np.mean([D[l, f][4] for f in range(5)])), 2)}
        for p in ("sigma", "konstan"):
            out[l][p] = [{"k": k, "rho_sev": a(lambda o, ac, e: spearmanr(o[p, k][0], ac)[0]),
                          "rho_sev_tb": a(lambda o, ac, e: spearmanr(o[p, k][1], ac)[0]),
                          "rho_err": a(lambda o, ac, e: spearmanr(o[p, k][0], e)[0]),
                          "rho_err_tb": a(lambda o, ac, e: spearmanr(o[p, k][1], e)[0]),
                          "frac89": a(lambda o, ac, e: o[p, k][2].mean())} for k in KS]
            print(l, p, out[l]["rms_sigma"], out[l]["rerata_sigma"])
            for r in out[l][p]:
                print("   ", r)
    (_hasil() / "k1c-dosis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
