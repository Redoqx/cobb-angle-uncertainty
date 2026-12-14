"""K2 -- kebenaran-diketahui: apakah operator maksimum sendiri menghilangkan informasi?

    conda run -n skoliosis python scripts/k2_kebenaran_diketahui.py [--k1]

P_sejati = P_hat - e, e ~ hukum L yang DIKETAHUI. Skor dihitung dari hukum yang
dipakai peramal (L_skor). Bila L_skor = L, modelnya benar; selain itu salah-model.
Galat resmi = |maks(P_hat) - maks(P_sejati)|; galat pasangan tetap = sudut
pasangan P(P_hat) pada keduanya. Tidak memakai landmark acuan sama sekali.

Skor: sd (naskah), dev = E|maks(P_hat+e) - maks(P_hat)| (skor ideal bila L benar),
tetap = sd sudut pasangan tetap. Benchmark: rho(sd, |N(0, sd^2)|).
Hukum: diag k=1, diag k=0.4, korelasi antar sudut dalam vertebra 0.8, t3 (ekor
berat), bias orientasi per vertebra, skor-salah (skor diag, kebenaran berkorelasi).
Lapisan near-tie: tertil jumlah pasangan dalam 1 sd pasangan tetap dari maksimum.
"""
from __future__ import annotations
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from scripts.x_bersama import DEG, LENGAN, muat, rho_baris, vektor_kemiringan  # noqa: E402
import numpy as np  # noqa: E402

IU = np.triu_indices(17, 1)
HUKUM = ("diag1", "diag04", "korelasi", "t3", "bias", "salah_korelasi")
NS, NR = 400, 200   # cuplikan skor, tarikan kebenaran


def sp(v):
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.arccos(np.clip(u @ np.swapaxes(u, -1, -2), 0, 1))[..., IU[0], IU[1]] * DEG


def tarik(hukum, sg, rng, n):
    """(n,68,2) galat kanvas."""
    if hukum == "diag1":
        return sg * rng.standard_normal((n, 68, 2))
    if hukum == "diag04":
        return 0.4 * sg * rng.standard_normal((n, 68, 2))
    if hukum == "korelasi":          # rho 0.8 antar 4 sudut satu vertebra
        z = rng.standard_normal((n, 17, 1, 2)) * np.sqrt(0.8)
        w = rng.standard_normal((n, 17, 4, 2)) * np.sqrt(0.2)
        return sg * (z + w).reshape(n, 68, 2)
    if hukum == "t3":
        return 0.4 * sg * rng.standard_t(3, (n, 68, 2)) / np.sqrt(3)
    if hukum == "bias":              # bias tetap per vertebra + diag 0.4
        return 0.4 * sg * rng.standard_normal((n, 68, 2))
    raise ValueError(hukum)


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    out = {h: {k: np.zeros((NR if k.startswith("g") else 1, n))
               for k in ("sd", "dev", "tetap", "gmaks", "gtetap")} for h in HUKUM}
    seri = np.zeros(n)
    for i in range(n):
        rng = np.random.default_rng([lengan_id[lengan], seed, i])
        sg = np.abs(d["sigma"][i])
        M = np.asarray(d["balik"][i])[:, :2]
        p0 = d["pred_asli"][i]
        a0 = sp(vektor_kemiringan(p0)); k = int(a0.argmax())
        for h in HUKUM:
            skor_h = "diag1" if h == "salah_korelasi" else h
            benar_h = "korelasi" if h == "salah_korelasi" else h
            e = tarik(skor_h, sg, rng, NS) @ M.T
            a = sp(vektor_kemiringan(p0[None] + e))
            m = a.max(1)
            out[h]["sd"][0, i] = m.std(ddof=1)
            out[h]["dev"][0, i] = np.abs(m - a0[k]).mean()
            out[h]["tetap"][0, i] = a[:, k].std(ddof=1)
            if h == "diag1":
                seri[i] = (a0 >= a0[k] - out[h]["tetap"][0, i]).sum()
            e = tarik(benar_h, sg, rng, NR)
            if h == "bias":          # rotasi sistematis tiap vertebra, sd 4 px kanvas
                b = rng.standard_normal((1, 17, 1, 2)) * np.array([1.0, -1.0])
                # kiri +b, kanan -b pada y -> memutar vertebra
                s = np.array([1.0, -1.0, 1.0, -1.0])[None, None, :]
                geser = np.zeros((1, 17, 4, 2)); geser[..., 1] = s * b[..., 1] * 0.3 * sg.mean()
                e = e + geser.reshape(1, 68, 2)
            at = sp(vektor_kemiringan(p0[None] - e @ M.T))
            out[h]["gmaks"][:, i] = np.abs(a0[k] - at.max(1))
            out[h]["gtetap"][:, i] = np.abs(a0[k] - at[:, k])
    return lengan, seed, out, seri


lengan_id = {l: i for i, l in enumerate(LENGAN)}


def rho(x, y):
    return rho_baris(np.broadcast_to(x, y.shape), y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--proses", type=int, default=8)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in (0,)])
    rng = np.random.default_rng(7)
    res = {}
    for l, s, out, seri in mentah:
        res[l] = {}
        t = np.quantile(seri, [1 / 3, 2 / 3])
        for h in HUKUM:
            o = out[h]
            z = np.abs(rng.standard_normal((2000, o["sd"].shape[1]))) * o["sd"]
            q = lambda v: [round(float(x), 3) for x in (np.mean(v), *np.percentile(v, [2.5, 97.5]))]  # noqa: E731
            r = {"rho_sd_maks": q(rho(o["sd"], o["gmaks"])),
                 "rho_dev_maks": q(rho(o["dev"], o["gmaks"])),
                 "rho_tetap_tetap": q(rho(o["tetap"], o["gtetap"])),
                 "rho_tetap_maks": q(rho(o["tetap"], o["gmaks"])),
                 "benchmark_sd": q(rho(o["sd"], z)), "seri": {}}
            for nm, m in (("sedikit", seri <= t[0]), ("banyak", seri > t[1])):
                r["seri"][nm] = [round(float(np.mean(rho(o["sd"][:, m], o["gmaks"][:, m]))), 3),
                                 round(float(np.mean(rho(o["tetap"][:, m], o["gtetap"][:, m]))), 3)]
            res[l][h] = r
            print(l, h, "sd~maks %s dev~maks %s tetap~tetap %s bench %s" % (
                r["rho_sd_maks"], r["rho_dev_maks"], r["rho_tetap_tetap"], r["benchmark_sd"]))
    (AKAR / "results" / "k2-kebenaran-diketahui.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
