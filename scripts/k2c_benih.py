"""K2c -- pemeriksaan independensi kontrol kebenaran-diketahui. PASCA-HOC.

    conda run -n skoliosis python scripts/k2c_benih.py
Sama dengan k2b_lipatan.py, dengan (1) dua pembangkit acak terpisah untuk skor dan
kebenaran, dan (2) donor skor dan donor kebenaran diambil dari dua paruh kelompok
pasien KALIBRASI yang saling lepas. Keluaran results/k2c-benih.json.
"""
from __future__ import annotations
import json
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from scripts.k1_cache import KE  # noqa: E402
from scripts.k1_cache import kelompok_putaran  # noqa: E402
kelompok = kelompok_putaran()
from scripts.k2_kebenaran_diketahui import NR, NS, sp, tarik  # noqa: E402
from scripts.k2b_lipatan import L  # noqa: E402
from scripts.x_bersama import acuan_asli, maju, rho_baris, vektor_kemiringan  # noqa: E402
from src.data import transforms as T  # noqa: E402
import numpy as np  # noqa: E402


def _hasil():
    from scripts.k1_cache import HASIL
    HASIL.mkdir(parents=True, exist_ok=True)
    return HASIL

HUKUM = ("diag1", "diag04", "korelasi", "t3", "donor", "salah_donor")


def satu(tugas):
    l, f = tugas
    c = np.load(KE / ("%s-seed0-k%d.npz" % (l, f)))
    Z = np.stack([(c["kalibrasi_mu"][i] - T.terapkan_titik(maju(c["kalibrasi_balik"][i]), acuan_asli(str(nm))))
                  / np.abs(c["kalibrasi_sigma"][i]) for i, nm in enumerate(c["kalibrasi_nama"])])
    gk = np.array([kelompok(str(n)) for n in c["kalibrasi_nama"]]); ug = np.random.default_rng(f).permutation(np.unique(gk))
    paruh = np.isin(gk, ug[: len(ug) // 2]); ZS, ZB = Z[paruh], Z[~paruh]
    n = len(c["uji_nama"]); out = {h: {"sd": np.zeros((1, n)), "g": np.zeros((NR, n))} for h in HUKUM}
    for i in range(n):
        rs = np.random.default_rng([1, L.index(l), f, i]); rb = np.random.default_rng([2, L.index(l), f, i])
        sg = np.abs(c["uji_sigma"][i]); M = np.asarray(c["uji_balik"][i])[:, :2]
        p0 = T.terapkan_titik(c["uji_balik"][i], c["uji_mu"][i]); a0 = sp(vektor_kemiringan(p0)).max()
        for h in HUKUM:
            sh = "diag1" if h == "salah_donor" else h; bh = "donor" if h == "salah_donor" else h
            es = (-ZS[rs.integers(0, len(ZS), NS)] * sg) if sh == "donor" else tarik(sh, sg, rs, NS)
            eb = (-ZB[rb.integers(0, len(ZB), NR)] * sg) if bh == "donor" else tarik(bh, sg, rb, NR)
            out[h]["sd"][0, i] = sp(vektor_kemiringan(p0[None] + es @ M.T)).max(1).std(ddof=1)
            out[h]["g"][:, i] = np.abs(a0 - sp(vektor_kemiringan(p0[None] + eb @ M.T)).max(1))
    return l, f, out


def main():
    with Pool(16) as p:
        D = {(l, f): o for l, f, o in p.map(satu, [(l, f) for l in L for f in range(5)], chunksize=1)}
    lama = json.loads((_hasil() / "k2b-lipatan.json").read_text()); res = {}
    bob = [D["dasar", f]["diag1"]["sd"].shape[1] for f in range(5)]
    for l in L:
        res[l] = {}
        for h in HUKUM:
            v = np.average([rho_baris(np.broadcast_to(D[l, f][h]["sd"], D[l, f][h]["g"].shape), D[l, f][h]["g"]) for f in range(5)], axis=0, weights=bob)
            res[l][h] = {"rho": [round(float(x), 3) for x in (v.mean(), *np.percentile(v, [2.5, 97.5]))], "k2b": lama[l][h]["sd~maks"][0]}
    d = [abs(res[l][h]["rho"][0] - res[l][h]["k2b"]) for l in L for h in HUKUM]
    res["beda_maks"] = round(max(d), 3)
    res["beda_maks_tanpa_donor"] = round(max(abs(res[l][h]["rho"][0] - res[l][h]["k2b"]) for l in L for h in HUKUM if "donor" not in h), 3)
    (_hasil() / "k2c-benih.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
