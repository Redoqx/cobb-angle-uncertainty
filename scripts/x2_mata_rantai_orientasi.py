"""X2 -- mata rantai orientasi: apakah sigma-hat tegak lurus memeringkat galat kemiringan?

    conda run -n skoliosis python -I scripts/x2_mata_rantai_orientasi.py --proses 12

PERTANYAAN. E2 membuktikan sudut hanya peka terhadap orientasi 17 vektor
kanan-kiri. Tabel X baris 1a (+0,27) menguji sigma-hat terhadap galat POSISI.
Yang relevan bagi sudut adalah komponen sigma-hat yang tegak lurus vektor
kemiringan, dibagi panjang vektornya. Apakah itu memeringkat galat
kemiringan per vertebra?

RANCANGAN (ditetapkan sebelum hasil X2 dilihat; sesudah X1/X1b)

  Per citra, per vertebra v (17):
    delta_v   galat kemiringan bertanda, derajat: arah(v_pred) - arah(v_acuan)
    tau_v     sd kemiringan tersirat sigma-hat, metode delta, piksel asli:
              Cov(v) = 1/4 sum_j M diag(sigma_j^2) M^T (4 titik vertebra,
              M bagian linear affine balik), tau = sqrt(n^T Cov n) / |v_pred|,
              n normal satuan v_pred.
    tau_mc_v  sd arah v dari 1000 cuplikan jalur naskah (validasi delta).
    s_v, eps_v  sigma posisi (rerata sqrt tr C_j) dan galat posisi (rerata
              jarak 4 titik) -- analog baris 1a pada tingkat vertebra.
  Ukuran
    (a) gabungan: rho(tau, |delta|) atas semua 17 x n vertebra
    (b) dalam citra: rho atas 17 vertebra per citra, dirata-ratakan
        -- apakah sigma-hat tahu vertebra MANA yang lebih buruk
    (c) antar citra pada pasangan tetap (dipilih pada mu-hat):
        rho(sqrt(tau_i^2 + tau_j^2), |delta_i - delta_j|)
    (d) analog posisi: rho(s, eps) gabungan dan dalam citra
    (e) rho(eps, |delta|): apakah galat posisi = galat kemiringan
    (f) plafon (a) dan (c): rho(tau, |N(0, tau^2)|)
    (g) validasi delta: rho(tau, tau_mc), median tau / tau_mc
  Bootstrap   B = 2000 atas ID citra (seluruh vertebra citra ikut).
  Subset      uji (50) dan gabung (150).

Keluaran: results/x2-mata-rantai-orientasi.json (tanpa landmark).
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
    B, DEG, LENGAN, SEED, SUBSET, muat, rho_baris, rng_citra, vektor_kemiringan)
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402,F401
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402


def bungkus(a):
    return (a + 180.0) % 360.0 - 180.0


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    vp = vektor_kemiringan(d["pred_asli"])                 # n,17,2
    vr = vektor_kemiringan(d["ref_asli"])
    arah_p = np.arctan2(vp[..., 1], vp[..., 0]) * DEG
    arah_r = np.arctan2(vr[..., 1], vr[..., 0]) * DEG
    delta = bungkus(arah_p - arah_r)
    L = np.linalg.norm(vp, axis=-1)
    nrm = np.stack([-vp[..., 1], vp[..., 0]], -1) / L[..., None]
    tau = np.zeros((n, 17)); s = np.zeros((n, 17)); tau_mc = np.zeros((n, 17))
    eps_pos = np.linalg.norm(d["pred_asli"] - d["ref_asli"], axis=-1).reshape(n, 17, 4).mean(-1)
    pasang = np.zeros((n, 2), int)
    gen = rng_citra(seed)
    for i in range(n):
        M = np.asarray(d["balik"][i])[:, :2]
        sg = np.abs(d["sigma"][i])                          # 68,2
        C = np.einsum("ab,jb,cb->jac", M, sg ** 2, M)      # 68,2,2
        s[i] = np.sqrt(np.trace(C, axis1=1, axis2=2)).reshape(17, 4).mean(-1)
        Cv = 0.25 * C.reshape(17, 4, 2, 2).sum(1)          # 17,2,2
        tau[i] = np.sqrt(np.einsum("va,vab,vb->v", nrm[i], Cv, nrm[i])) / L[i] * DEG
        rng = next(gen)
        e = rng.standard_normal((T_CUPLIKAN, 68, 2))
        kan = d["mu"][i][None] + sg[None] * e
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        vc = vektor_kemiringan(asli)
        a = np.arctan2(vc[..., 1], vc[..., 0]) * DEG
        tau_mc[i] = bungkus(a - arah_p[i][None]).std(0, ddof=1)
        # pasangan tetap pada mu-hat (sudut antar vektor, tanpa cabang)
        u = vp[i] / L[i][:, None]
        ang = np.arccos(np.clip(u @ u.T, 0, 1))
        pasang[i] = np.unravel_index(np.argmax(ang), ang.shape)
    return dict(lengan=lengan, seed=seed, delta=delta, tau=tau, tau_mc=tau_mc,
                s=s, eps=eps_pos, pasang=pasang, L=L)


def rho_gabung(x, y, idx=None):
    """x, y (seed, n, 17). rho atas semua vertebra; idx (B, n) untuk bootstrap."""
    if idx is None:
        return float(np.nanmean(rho_baris(x.reshape(x.shape[0], -1),
                                          y.reshape(y.shape[0], -1))))
    out = np.empty(len(idx))
    for b, ii in enumerate(idx):
        out[b] = np.nanmean(rho_baris(x[:, ii].reshape(x.shape[0], -1),
                                      y[:, ii].reshape(y.shape[0], -1)))
    return out


def rho_dalam(x, y):
    """rho atas 17 vertebra per citra -> (seed, n)."""
    return rho_baris(x, y)


def ci(t0, tb):
    lo, hi = np.nanpercentile(tb, [2.5, 97.5])
    return {"T": round(float(t0), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def plafon(sd, rng, R=500):
    z = np.abs(rng.standard_normal((R,) + sd.shape)) * sd[None]
    flat = lambda a: a.reshape(a.shape[:-2] + (-1,)) if a.ndim == 4 else a  # noqa: E731
    r = np.nanmean(rho_baris(flat(np.broadcast_to(sd, z.shape)), flat(z)), -1)
    return {"rerata": round(float(r.mean()), 4),
            "p2_5_p97_5": [round(float(x), 4) for x in np.percentile(r, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in SEED])
    per = {}
    for m in mentah:
        per.setdefault(m["lengan"], {})[m["seed"]] = m
    rng = np.random.default_rng(20261118)
    hasil = {"lengan": {}}
    for l in LENGAN:
        hl = {}
        for sub, sl in SUBSET.items():
            n = sl.stop - sl.start
            idx = np.random.default_rng(20261116 + n).integers(0, n, size=(B, n))
            S = lambda k: np.stack([per[l][s][k][sl] for s in SEED])  # noqa: E731
            dl, tau, tmc, sv, ev = S("delta"), S("tau"), S("tau_mc"), S("s"), S("eps")
            ad = np.abs(dl)
            # pasangan tetap
            pas = S("pasang")
            ii = np.arange(n)
            tau_p = np.stack([np.sqrt(tau[k, ii, pas[k, :, 0]] ** 2 + tau[k, ii, pas[k, :, 1]] ** 2)
                              for k in range(len(SEED))])
            g_p = np.stack([np.abs(dl[k, ii, pas[k, :, 0]] - dl[k, ii, pas[k, :, 1]])
                            for k in range(len(SEED))])
            dalam = lambda x, y: (  # noqa: E731
                float(np.nanmean(rho_dalam(x, y))),
                np.nanmean(np.nanmean(rho_dalam(x, y), 0)[idx], 1))
            r_dt = dalam(tau, ad); r_ds = dalam(sv, ev); r_de = dalam(ev, ad)
            pc = lambda x, y: ci(np.nanmean(rho_baris(x, y)),  # noqa: E731
                                 np.nanmean(rho_baris(x[:, idx], y[:, idx]), 0))
            hl[sub] = {
                "a_gabung_tau_vs_abs_delta": ci(rho_gabung(tau, ad), rho_gabung(tau, ad, idx)),
                "b_dalam_citra_tau_vs_abs_delta": ci(*r_dt),
                "c_pasangan_tetap": pc(tau_p, g_p),
                "d_posisi_gabung_s_vs_eps": ci(rho_gabung(sv, ev), rho_gabung(sv, ev, idx)),
                "d_posisi_dalam_citra": ci(*r_ds),
                "e_eps_vs_abs_delta_gabung": ci(rho_gabung(ev, ad), rho_gabung(ev, ad, idx)),
                "e_eps_vs_abs_delta_dalam": ci(*r_de),
                "f_plafon_a": plafon(tau, rng),
                "f_plafon_c": plafon(tau_p, rng),
                "g_delta_vs_mc_rho": round(rho_gabung(tau, tmc), 4),
                "g_median_rasio_tau_mc": round(float(np.median(tau / tmc)), 4),
                "median_tau_deg": round(float(np.median(tau)), 3),
                "median_abs_delta_deg": round(float(np.median(ad)), 3),
                "rasio_rms_delta_rms_tau": round(float(np.sqrt((dl ** 2).mean()) / np.sqrt((tau ** 2).mean())), 3),
                "cakupan_1sd": round(float((ad <= tau).mean()), 4),
            }
        hasil["lengan"][l] = hl
    for l in LENGAN:
        for sub in SUBSET:
            h = hasil["lengan"][l][sub]
            f = lambda k: "%+.3f %s" % (h[k]["T"], h[k]["ci95"])  # noqa: E731
            print("== %s %s" % (l, sub))
            print("   (a) tau~|delta| gabung %s  plafon %+.3f" % (f("a_gabung_tau_vs_abs_delta"), h["f_plafon_a"]["rerata"]))
            print("   (b) dalam citra       %s" % f("b_dalam_citra_tau_vs_abs_delta"))
            print("   (c) pasangan tetap    %s  plafon %+.3f" % (f("c_pasangan_tetap"), h["f_plafon_c"]["rerata"]))
            print("   (d) s~eps gabung %s  dalam %s" % (f("d_posisi_gabung_s_vs_eps"), f("d_posisi_dalam_citra")))
            print("   (e) eps~|delta| gabung %s  dalam %s" % (f("e_eps_vs_abs_delta_gabung"), f("e_eps_vs_abs_delta_dalam")))
            print("   (g) delta vs MC rho %.3f rasio %.3f | med tau %.2f  med|delta| %.2f  rms rasio %.2f  cakupan1sd %.2f"
                  % (h["g_delta_vs_mc_rho"], h["g_median_rasio_tau_mc"], h["median_tau_deg"],
                     h["median_abs_delta_deg"], h["rasio_rms_delta_rms_tau"], h["cakupan_1sd"]))
    out = AKAR / "results" / "x2-mata-rantai-orientasi.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
