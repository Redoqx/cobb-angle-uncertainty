"""X3b -- eksploratif sesudah X3: apakah cuplikan maksimum dikuasai vertebra paling tidak pasti?

    conda run -n skoliosis python -I scripts/x3b_seleksi_derau.py --proses 12

Per citra (sigma-hat x k, eps naskah), untuk k = 1 dan k = 0,4 (skala di mana
tau kira-kira sama dengan galat kemiringan nyata, X2: RMS rasio ~0,35-0,45):
  rasio_tau_pilih  rerata tau pasangan argmax CUPLIKAN / tau pasangan mu-hat
  frac_top3        fraksi cuplikan yang pasangan argmax-nya memuat salah satu
                   dari 3 vertebra dengan tau terbesar di citra itu
  sd_mc, ganti     seperti X3
Uji: rho(ukuran, keparahan), tertil. Bila profil datar membuat maksimum
dikuasai derau, rasio_tau_pilih dan frac_top3 tinggi pada kurva ringan.
Keluaran: results/x3b-seleksi-derau.json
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
    LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, muat, rng_citra, vektor_kemiringan)
from scripts.x3_mekanisme_pembalikan import IU, sudut_pasangan  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402

DEG = 180 / np.pi
GRID = (1.0, 0.4)


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    o = {k: {m: np.zeros(n) for m in ("rasio_tau_pilih", "frac_top3", "sd_mc", "ganti",
                                      "inflasi")} for k in GRID}
    gen = rng_citra(seed)
    for i in range(n):
        rng = next(gen)
        e = rng.standard_normal((T_CUPLIKAN, 68, 2))
        vp = vektor_kemiringan(d["pred_asli"][i])
        L = np.linalg.norm(vp, axis=-1)
        nrm = np.stack([-vp[:, 1], vp[:, 0]], -1) / L[:, None]
        M = np.asarray(d["balik"][i])[:, :2]
        sg = np.abs(d["sigma"][i])
        C = np.einsum("ab,jb,cb->jac", M, sg ** 2, M)
        Cv = 0.25 * C.reshape(17, 4, 2, 2).sum(1)
        tau = np.sqrt(np.einsum("va,vab,vb->v", nrm, Cv, nrm)) / L * DEG
        tp = np.sqrt(tau[IU[0]] ** 2 + tau[IU[1]] ** 2)          # 136
        top3 = set(np.argsort(tau)[-3:].tolist())
        mem = np.array([(a in top3) or (b in top3) for a, b in zip(*IU)])
        k0 = int(np.argmax(sudut_pasangan(vp)))
        for k in GRID:
            kan = d["mu"][i][None] + k * sg[None] * e
            asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
            r = cobb_angles_batch(asli, float(d["tinggi"][i]))
            am = sudut_pasangan(vektor_kemiringan(asli)).argmax(1)
            o[k]["rasio_tau_pilih"][i] = tp[am].mean() / tp[k0]
            o[k]["frac_top3"][i] = mem[am].mean()
            o[k]["sd_mc"][i] = r["main"].std(ddof=1)
            o[k]["ganti"][i] = (am != k0).mean()
            o[k]["inflasi"][i] = r["main"].mean() - d["sudut_pred"][i, 0]
    return lengan, seed, o, d["sudut_acuan"][:, 0], np.abs(d["sudut_pred"][:, 0] - d["sudut_acuan"][:, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in SEED])
    per = {}
    for l, s, o, ac, g in mentah:
        per.setdefault(l, {})[s] = (o, ac, g)
    hasil = {"catatan": "eksploratif, sesudah X3", "lengan": {}}
    sl = SUBSET["gabung"]; idx = indeks_bootstrap(150)
    for l in LENGAN:
        ac = np.stack([per[l][s][1][sl] for s in SEED])
        g = np.stack([per[l][s][2][sl] for s in SEED])
        hk = {}
        for k in GRID:
            S = lambda m: np.stack([per[l][s][0][k][m][sl] for s in SEED])  # noqa: E731
            q = np.percentile(ac, [33.3, 66.7])
            masks = {"ringan": ac <= q[0], "sedang": (ac > q[0]) & (ac <= q[1]), "berat": ac > q[1]}
            hk[str(k)] = {
                "rho_keparahan": {m: T_ci(S(m), ac, idx) for m in
                                  ("rasio_tau_pilih", "frac_top3", "sd_mc", "ganti", "inflasi")},
                "rho_sd_mc_galat": T_ci(S("sd_mc"), g, idx),
                "tertil": {nm: {m: round(float(S(m)[mk].mean()), 3) for m in
                                ("rasio_tau_pilih", "frac_top3", "sd_mc", "ganti", "inflasi")}
                           for nm, mk in masks.items()}}
        hasil["lengan"][l] = hk
        for k in GRID:
            h = hk[str(k)]
            print("== %s k=%.1f | rho sd_mc~galat %+.3f | vs keparahan: %s"
                  % (l, k, h["rho_sd_mc_galat"]["T"],
                     "  ".join("%s %+.3f" % (m, v["T"]) for m, v in h["rho_keparahan"].items())))
            for nm, t in h["tertil"].items():
                print("     %-7s %s" % (nm, "  ".join("%s %.2f" % kv for kv in t.items())))
    out = AKAR / "results" / "x3b-seleksi-derau.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
