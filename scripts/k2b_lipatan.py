"""K2b -- kebenaran-diketahui pada prediksi K1 (per pasien), seed 0, 5 lipatan.

    conda run -n skoliosis python scripts/k2b_lipatan.py
Sama dengan k2_kebenaran_diketahui.py, ditambah hukum 'donor': galat = residual
penuh citra KALIBRASI lipatan sama / sigma-hat donor x sigma-hat citra ini
(memuat bias dan korelasi nyata). Pasangan skor -> kebenaran:
  diag1, diag04, korelasi, t3, donor   skor dan kebenaran hukum yang sama
  bias, salah_korelasi, salah_donor    skor diag, kebenaran lain
Rho dalam lipatan, rerata berbobot n, rerata atas NR tarikan kebenaran;
[2.5, 97.5] = rentang antar tarikan (interval simulasi, bukan CI populasi).
"""
from __future__ import annotations
import json
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from scripts.k1_cache import KE  # noqa: E402
from scripts.k2_kebenaran_diketahui import NR, NS, sp, tarik  # noqa: E402
from scripts.x_bersama import acuan_asli, maju, rho_baris, vektor_kemiringan  # noqa: E402
from src.data import transforms as T  # noqa: E402
import numpy as np  # noqa: E402


def _hasil():
    from scripts.k1_cache import HASIL
    HASIL.mkdir(parents=True, exist_ok=True)
    return HASIL

L = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]
HUKUM = ("diag1", "diag04", "korelasi", "t3", "donor", "bias", "salah_korelasi", "salah_donor")


def satu(tugas):
    l, f = tugas
    c = np.load(KE / ("%s-seed0-k%d.npz" % (l, f)))
    Z = np.stack([(c["kalibrasi_mu"][i] - T.terapkan_titik(maju(c["kalibrasi_balik"][i]), acuan_asli(str(nm))))
                  / np.abs(c["kalibrasi_sigma"][i]) for i, nm in enumerate(c["kalibrasi_nama"])])
    n = len(c["uji_nama"])
    out = {h: {k: np.zeros((NR if k.startswith("g") else 1, n)) for k in ("sd", "dev", "tetap", "gmaks", "gtetap")} for h in HUKUM}
    seri = np.zeros(n)
    for i in range(n):
        rng = np.random.default_rng([20261130, L.index(l), f, i])
        sg = np.abs(c["uji_sigma"][i]); M = np.asarray(c["uji_balik"][i])[:, :2]
        p0 = T.terapkan_titik(c["uji_balik"][i], c["uji_mu"][i])
        a0 = sp(vektor_kemiringan(p0)); k = int(a0.argmax())
        for h in HUKUM:
            sh = {"salah_korelasi": "diag1", "salah_donor": "diag1", "bias": "diag04"}.get(h, h)
            bh = {"salah_korelasi": "korelasi", "salah_donor": "donor", "bias": "diag04"}.get(h, h)
            g = lambda x, m: (-Z[rng.integers(0, len(Z), m)] * sg) if x == "donor" else tarik(x, sg, rng, m)  # noqa: E731
            a = sp(vektor_kemiringan(p0[None] + g(sh, NS) @ M.T)); m = a.max(1)
            o = out[h]
            o["sd"][0, i], o["dev"][0, i], o["tetap"][0, i] = m.std(ddof=1), np.abs(m - a0[k]).mean(), a[:, k].std(ddof=1)
            if h == "diag1":
                seri[i] = (a0 >= a0[k] - o["tetap"][0, i]).sum()
            e = g(bh, NR)                      # kebenaran = P_hat + e (e = acuan - mu)
            if h == "bias":
                b = rng.standard_normal((1, 17, 1)) * 0.3 * sg.mean()
                s = np.zeros((1, 17, 4, 2)); s[..., 1] = b * np.array([1.0, -1.0, 1.0, -1.0])
                e = e + s.reshape(1, 68, 2)
            at = sp(vektor_kemiringan(p0[None] + e @ M.T))
            o["gmaks"][:, i] = np.abs(a0[k] - at.max(1)); o["gtetap"][:, i] = np.abs(a0[k] - at[:, k])
    return l, f, out, seri


def main():
    with Pool(20) as p:
        mentah = p.map(satu, [(l, f) for l in L for f in range(5)], chunksize=1)
    rng = np.random.default_rng(7); D = {(l, f): (o, s) for l, f, o, s in mentah}; res = {}
    bob = np.array([len(D["dasar", f][1]) for f in range(5)])
    q = lambda v: [round(float(x), 3) for x in (np.mean(v), *np.percentile(v, [2.5, 97.5]))]  # noqa: E731
    r = lambda x, y: rho_baris(np.broadcast_to(x, y.shape), y)  # noqa: E731
    for l in L:
        res[l] = {}
        for h in HUKUM:
            def lip(fn):
                return np.average([fn(D[l, f][0][h], D[l, f][1]) for f in range(5)], axis=0, weights=bob)
            e = {"sd~maks": q(lip(lambda o, s: r(o["sd"], o["gmaks"]))),
                 "dev~maks": q(lip(lambda o, s: r(o["dev"], o["gmaks"]))),
                 "tetap~tetap": q(lip(lambda o, s: r(o["tetap"], o["gtetap"]))),
                 "benchmark_sd": q(lip(lambda o, s: r(o["sd"], np.abs(rng.standard_normal((2000, len(s)))) * o["sd"])))}
            for nm, pil in (("sedikit_seri", lambda s: s <= np.median(s)), ("banyak_seri", lambda s: s > np.median(s))):
                e[nm] = [round(float(np.mean(lip(lambda o, s: r(o["sd"][:, pil(s)], o["gmaks"][:, pil(s)])))), 3),
                         round(float(np.mean(lip(lambda o, s: r(o["tetap"][:, pil(s)], o["gtetap"][:, pil(s)])))), 3)]
            res[l][h] = e
            print(l, h, e["sd~maks"], "dev", e["dev~maks"], "tetap", e["tetap~tetap"], "bench", e["benchmark_sd"], "seri", e["sedikit_seri"], e["banyak_seri"])
    (_hasil() / "k2b-lipatan.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
