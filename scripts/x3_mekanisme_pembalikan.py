"""X3 -- mekanisme pembalikan: mengapa sebaran TURUN saat keparahan naik?

    conda run -n skoliosis python -I scripts/x3_mekanisme_pembalikan.py --proses 12

RANCANGAN (ditetapkan sebelum X3 dilihat; sesudah X1, X1b, X2)

  Hipotesis
    H-seri   Pada kurva ringan profil kemiringan datar: banyak pasangan
             hampir seri dengan pasangan maksimum, cuplikan berganti
             pasangan, dan sd sudut maksimum membesar. Pada kurva berat
             maksimumnya tegas.
    H-geom   tau (sd kemiringan tersirat) sendiri mengecil pada kurva berat
             (panjang vektor L, atau sigma-hat, berubah dengan keparahan).
    H-batas  Plafon 90 derajat (E1: ~1/3 pembalikan pada `dasar`).
  Ukuran per citra (sigma-hat, eps naskah)
    sd_mc        sd sudut utama resmi (= naskah)
    sd_tb        sd sudut utama tanpa batas (maks |alpha_i - alpha_j|)
    sd_tetap     sd sudut antara pasangan tetap (dipilih pada mu-hat)
    sd_delta     sqrt(tau_i^2 + tau_j^2), analitik, pasangan tetap
    ganti        fraksi cuplikan yang pasangan argmax-nya != pasangan mu-hat
    z_celah      (theta_maks - theta_kedua) / sd_delta, theta_kedua = sudut
                 pasangan terbesar berikutnya yang berbeda himpunan
    n_seri       jumlah pasangan dengan theta >= theta_maks - sd_delta
    inflasi      rerata cuplikan sudut utama - sudut titik (winner's curse)
    tau_rerata, L_rerata   rerata atas 17 vertebra
  Uji
    rho(ukuran, sudut acuan) untuk semua di atas.
    Kalau H-seri benar: sd_tetap dan sd_delta TIDAK berbalik (rho ~ 0 atau
    positif), z_celah naik dan ganti turun dengan keparahan, dan rho parsial
    (sd_mc, keparahan | z_celah) mendekati nol.
    Kalau H-geom benar: sd_delta sendiri sudah berbalik.
  Subset uji (50) dan gabung (150); bootstrap B = 2000 atas ID citra.

Keluaran: results/x3-mekanisme-pembalikan.json (tanpa landmark).
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from scripts.x_bersama import (  # noqa: E402
    DEG, LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, muat, rng_citra,
    vektor_kemiringan)
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

T5 = AKAR / "results" / "t5t7"
IU = np.triu_indices(17, 1)


def sudut_pasangan(v):
    """(..., 17, 2) -> (..., 136) sudut antar vektor (derajat), dijepit seperti resmi."""
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    c = np.clip(u @ np.swapaxes(u, -1, -2), 0, 1)
    return np.arccos(c)[..., IU[0], IU[1]] * DEG


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    keys = ("sd_mc", "sd_tb", "sd_tetap", "sd_delta", "ganti", "z_celah", "n_seri",
            "inflasi", "tau_rerata", "L_rerata", "sigma_rerata")
    o = {k: np.zeros(n) for k in keys}
    gen = rng_citra(seed)
    for i in range(n):
        vp = vektor_kemiringan(d["pred_asli"][i])
        L = np.linalg.norm(vp, axis=-1)
        nrm = np.stack([-vp[:, 1], vp[:, 0]], -1) / L[:, None]
        M = np.asarray(d["balik"][i])[:, :2]
        sg = np.abs(d["sigma"][i])
        C = np.einsum("ab,jb,cb->jac", M, sg ** 2, M)
        Cv = 0.25 * C.reshape(17, 4, 2, 2).sum(1)
        tau = np.sqrt(np.einsum("va,vab,vb->v", nrm, Cv, nrm)) / L * DEG
        th = sudut_pasangan(vp)                              # 136
        k = int(np.argmax(th)); pi, pj = IU[0][k], IU[1][k]
        sdd = float(np.sqrt(tau[pi] ** 2 + tau[pj] ** 2))
        urut = np.sort(th)[::-1]
        o["sd_delta"][i] = sdd
        o["z_celah"][i] = (urut[0] - urut[1]) / sdd
        o["n_seri"][i] = int((th >= urut[0] - sdd).sum())
        o["tau_rerata"][i] = tau.mean(); o["L_rerata"][i] = L.mean()
        o["sigma_rerata"][i] = np.sqrt(np.trace(C, axis1=1, axis2=2)).mean()
        rng = next(gen)
        e = rng.standard_normal((T_CUPLIKAN, 68, 2))
        kan = d["mu"][i][None] + sg[None] * e
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        r = cobb_angles_batch(asli, float(d["tinggi"][i]))
        o["sd_mc"][i] = r["main"].std(ddof=1)
        o["inflasi"][i] = r["main"].mean() - d["sudut_pred"][i, 0]
        vc = vektor_kemiringan(asli)
        thc = sudut_pasangan(vc)                             # T,136
        o["sd_tetap"][i] = thc[:, k].std(ddof=1)
        o["ganti"][i] = (thc.argmax(1) != k).mean()
        a = np.arctan2(vc[..., 1], vc[..., 0]) * DEG
        o["sd_tb"][i] = (a.max(1) - a.min(1)).std(ddof=1)
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed))).read_text())
                     ["per_citra"]["sd_mc"])[:, 0]
    cek = float(np.abs(o["sd_mc"][100:] - ref).max())
    o["acuan"] = d["sudut_acuan"][:, 0]
    o["galat"] = np.abs(d["sudut_pred"][:, 0] - d["sudut_acuan"][:, 0])
    return lengan, seed, o, cek


def rho_parsial(x, y, z):
    """Spearman parsial rho(x, y | z) per baris (seed, n)."""
    rk = lambda a: rankdata(a, axis=-1)  # noqa: E731
    X, Y, Z = rk(x), rk(y), rk(z)
    def resid(a, b):
        b_ = b - b.mean(-1, keepdims=True); a_ = a - a.mean(-1, keepdims=True)
        beta = (a_ * b_).sum(-1, keepdims=True) / (b_ ** 2).sum(-1, keepdims=True)
        return a_ - beta * b_
    rx, ry = resid(X, Z), resid(Y, Z)
    return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in SEED])
    cek = max(m[3] for m in mentah)
    print("Pemeriksaan sd_mc uji vs naskah: selisih maks %.2e" % cek)
    if cek > 1e-9:
        raise SystemExit("tidak mereproduksi naskah")
    per = {}
    for l, s, o, _ in mentah:
        per.setdefault(l, {})[s] = o
    UKUR = ("sd_mc", "sd_tb", "sd_tetap", "sd_delta", "ganti", "z_celah", "n_seri",
            "inflasi", "tau_rerata", "L_rerata", "sigma_rerata", "galat")
    hasil = {"pemeriksaan_sd_mc": cek, "lengan": {}}
    for l in LENGAN:
        hl = {}
        for sub, sl in SUBSET.items():
            idx = indeks_bootstrap(sl.stop - sl.start)
            S = lambda k: np.stack([per[l][s][k][sl] for s in SEED])  # noqa: E731
            ac = S("acuan")
            h = {"rho_vs_keparahan": {k: T_ci(S(k), ac, idx) for k in UKUR}}
            pz = rho_parsial(S("sd_mc"), ac, S("z_celah"))
            pzb = np.nanmean(np.stack([rho_parsial(S("sd_mc")[:, ii], ac[:, ii],
                                                   S("z_celah")[:, ii]) for ii in idx[:1000]]), 1)
            h["parsial_sd_mc_keparahan_given_z_celah"] = {
                "T": round(float(np.nanmean(pz)), 4),
                "ci95": [round(float(x), 4) for x in np.nanpercentile(pzb, [2.5, 97.5])]}
            pg = rho_parsial(S("sd_mc"), ac, S("ganti"))
            h["parsial_sd_mc_keparahan_given_ganti"] = round(float(np.nanmean(pg)), 4)
            h["rho_sd_mc_vs_ganti"] = T_ci(S("sd_mc"), S("ganti"), idx)
            h["rho_sd_mc_vs_z_celah"] = T_ci(S("sd_mc"), S("z_celah"), idx)
            h["rho_inflasi_vs_galat"] = T_ci(S("inflasi"), S("galat"), idx)
            h["median"] = {k: round(float(np.median(S(k))), 3) for k in UKUR}
            # tertil keparahan
            q = np.percentile(ac, [33.3, 66.7])
            ter = {}
            for nm, m in (("ringan", ac <= q[0]), ("sedang", (ac > q[0]) & (ac <= q[1])),
                          ("berat", ac > q[1])):
                ter[nm] = {k: round(float(S(k)[m].mean()), 3)
                           for k in ("sd_mc", "sd_tetap", "sd_delta", "ganti", "z_celah",
                                     "n_seri", "inflasi", "galat")}
            h["tertil"] = ter
            hl[sub] = h
        hasil["lengan"][l] = hl
    for l in LENGAN:
        for sub in SUBSET:
            h = hasil["lengan"][l][sub]; r = h["rho_vs_keparahan"]
            print("== %s %s" % (l, sub))
            print("   rho vs keparahan: " + "  ".join("%s %+.3f" % (k, r[k]["T"]) for k in UKUR))
            print("   parsial(sd_mc,kep|z_celah) %+.3f %s  |ganti %+.3f | sd_mc~ganti %+.3f  sd_mc~z %+.3f  inflasi~galat %+.3f"
                  % (h["parsial_sd_mc_keparahan_given_z_celah"]["T"],
                     h["parsial_sd_mc_keparahan_given_z_celah"]["ci95"],
                     h["parsial_sd_mc_keparahan_given_ganti"], h["rho_sd_mc_vs_ganti"]["T"],
                     h["rho_sd_mc_vs_z_celah"]["T"], h["rho_inflasi_vs_galat"]["T"]))
            for nm, t in h["tertil"].items():
                print("   %-7s " % nm + "  ".join("%s %.2f" % (k, v) for k, v in t.items()))
    out = AKAR / "results" / "x3-mekanisme-pembalikan.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
