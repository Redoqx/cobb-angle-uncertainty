"""X1b -- mengapa oracle pun gagal: plafon peringkat dan dekomposisi galat.

    conda run -n skoliosis python -I scripts/x1b_plafon_peringkat.py --proses 12

Ditambahkan SESUDAH X1 dilihat (eksploratif, dicatat demikian). X1 menemukan
bahwa sigma oracle (|galat landmark| yang sebenarnya) yang dirambatkan pun
hanya memberi rho ~ +0,03..+0,14. Tiga pertanyaan:

  (a) PLAFON. Andaikan galat sudut per citra BENAR-BENAR berdistribusi
      N(0, s_i^2) dengan s_i = sd_mc citra itu (kalibrasi sempurna per citra).
      Berapa rho(s, |galat|) yang dapat diharapkan? Itu batas atas yang
      dapat dicapai sebaran mana pun dengan keragaman antar citra sebesar
      sd_mc, karena satu galat yang terealisasi adalah satu tarikan acak.
      Disimulasikan 2000 kali per lengan-seed; dilaporkan rerata dan
      persentil 2,5/97,5. Dihitung juga untuk keragaman sd dari varian
      oracle X1 dan untuk keragaman galat itu sendiri.
  (b) PASANGAN TETAP + ORACLE. Sudut antara dua vertebra yang dipilih pada
      mu-hat; galatnya = sudut pasangan itu pada prediksi - pada acuan.
      sd oracle (|e| per koordinat, 8 landmark pasangan saja) dirambatkan.
      Ini perambatan murni tanpa pemilihan.
  (c) DEKOMPOSISI GALAT sudut utama (acuan dihitung ulang dari landmark
      acuan dengan rumus yang sama):
        galat = [theta_pred(P) - theta_ref(P)]   kemiringan, P = pasangan prediksi
              + [theta_ref(P) - theta_ref(R)]    pemilihan, R = pasangan acuan (<= 0)
      Fraksi citra dengan P != R, dan bagian varians tiap suku.

Keluaran: results/x1b-plafon-peringkat.json (tanpa landmark).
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
    DEG, LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, muat, rho_baris, rng_citra,
    vektor_kemiringan)
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402

T5 = AKAR / "results" / "t5t7"
X1 = AKAR / "results" / "x1-kontrol-oracle.json"


def pasangan(p):
    """(68,2) -> (i, j, theta derajat) pasangan argmax kode resmi (tanpa cabang)."""
    v = vektor_kemiringan(p)
    m = np.linalg.norm(v, axis=-1)
    c = np.clip(np.nan_to_num(v @ v.T / (m[:, None] * m[None]), nan=1.0), 0, 1)
    s = np.arccos(c)
    i, j = np.unravel_index(np.argmax(s), s.shape)
    return int(i), int(j), float(s[i, j] * DEG)


def sudut_ij(p, i, j):
    v = vektor_kemiringan(p)
    a, b = v[..., i, :], v[..., j, :]
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.arccos(np.clip(c, 0, 1)) * DEG


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    sd_mc = np.zeros(n)
    sd_tetap_or = np.zeros(n); sd_tetap_hat = np.zeros(n)
    g_tetap = np.zeros(n); g_kem = np.zeros(n); g_pil = np.zeros(n)
    beda_pasangan = np.zeros(n, bool); ref_hitung = np.zeros(n)
    e = d["mu"] - d["ref_kanvas"]
    gen = rng_citra(seed)
    for i in range(n):
        rng = next(gen)
        eps = rng.standard_normal((T_CUPLIKAN, 68, 2))
        pi, pj, th_p = pasangan(d["pred_asli"][i])
        ri, rj, th_r = pasangan(d["ref_asli"][i])
        ref_hitung[i] = th_r
        th_ref_P = float(sudut_ij(d["ref_asli"][i], pi, pj))
        g_kem[i] = th_p - th_ref_P
        g_pil[i] = th_ref_P - th_r
        beda_pasangan[i] = {pi, pj} != {ri, rj}
        g_tetap[i] = abs(th_p - th_ref_P)
        # sigma-hat penuh (= sd_mc) dan pasangan tetap
        kan = d["mu"][i][None] + np.abs(d["sigma"][i])[None] * eps
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        sd_mc[i] = cobb_angles_batch(asli, float(d["tinggi"][i]))["main"].std(ddof=1)
        sd_tetap_hat[i] = sudut_ij(asli, pi, pj).std(ddof=1)
        # oracle hanya pada 8 landmark pasangan tetap
        so = np.zeros((68, 2))
        for v in (pi, pj):
            so[4 * v:4 * v + 4] = np.abs(e[i][4 * v:4 * v + 4])
        kan = d["mu"][i][None] + so[None] * eps
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        sd_tetap_or[i] = sudut_ij(asli, pi, pj).std(ddof=1)
    galat = np.abs(d["sudut_pred"][:, 0] - d["sudut_acuan"][:, 0])
    return dict(lengan=lengan, seed=seed, sd_mc=sd_mc, sd_tetap_hat=sd_tetap_hat,
                sd_tetap_or=sd_tetap_or, g_tetap=g_tetap, g_kem=g_kem, g_pil=g_pil,
                beda=beda_pasangan, galat=galat, ref_hitung=ref_hitung,
                ref_csv=d["sudut_acuan"][:, 0])


def plafon(sd, rng, R=2000):
    """sd (seed, n). rho(sd, |N(0, sd^2)|), rerata antar seed, R simulasi."""
    z = np.abs(rng.standard_normal((R,) + sd.shape)) * sd[None]
    r = rho_baris(np.broadcast_to(sd, z.shape), z).mean(-1)   # (R,)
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
    rng = np.random.default_rng(20261117)
    hasil = {"catatan": "eksploratif, dirancang sesudah X1 dilihat", "lengan": {}}
    for l in LENGAN:
        hl = {}
        for sub, sl in SUBSET.items():
            idx = indeks_bootstrap(sl.stop - sl.start)
            S = lambda k: np.stack([per[l][s][k][sl] for s in SEED])  # noqa: E731
            sd, g = S("sd_mc"), S("galat")
            gk, gp = S("g_kem"), S("g_pil")
            tot = gk + gp
            ref_selisih = np.abs(S("ref_hitung") - S("ref_csv"))
            hl[sub] = {
                "plafon_kalibrasi_sempurna_sd_mc": plafon(sd, rng),
                "plafon_kalibrasi_sempurna_sd_tetap_hat": plafon(S("sd_tetap_hat"), rng),
                "cv_sd_mc": round(float((sd.std(1, ddof=1) / sd.mean(1)).mean()), 3),
                "rho_sd_mc_galat": T_ci(sd, g, idx),
                "tetap": {
                    "rho_hat": T_ci(S("sd_tetap_hat"), S("g_tetap"), idx),
                    "rho_oracle_8titik": T_ci(S("sd_tetap_or"), S("g_tetap"), idx),
                    "plafon_oracle_8titik": plafon(S("sd_tetap_or"), rng),
                },
                "dekomposisi": {
                    "frac_pasangan_beda": round(float(S("beda").mean()), 4),
                    "var_kemiringan": round(float(gk.var(1).mean()), 3),
                    "var_pemilihan": round(float(gp.var(1).mean()), 3),
                    "var_total_signed": round(float(tot.var(1).mean()), 3),
                    "rerata_pemilihan": round(float(gp.mean()), 3),
                    "rho_abs_kemiringan_galat": T_ci(np.abs(gk), g, idx),
                    "rho_abs_pemilihan_galat": T_ci(np.abs(gp), g, idx),
                    "rho_sd_mc_abs_kemiringan": T_ci(sd, np.abs(gk), idx),
                    "rho_sd_mc_abs_pemilihan": T_ci(sd, np.abs(gp), idx),
                    "selisih_acuan_hitung_vs_csv_median": round(float(np.median(ref_selisih)), 3),
                    "selisih_acuan_hitung_vs_csv_p95": round(float(np.percentile(ref_selisih, 95)), 3),
                },
            }
        hasil["lengan"][l] = hl

    # plafon untuk varian oracle X1 (keragaman sd-nya) tidak dihitung ulang di
    # sini; X1 tidak menyimpan sd per citra. Cukup sd_mc dan pasangan tetap.
    for l in LENGAN:
        for sub in SUBSET:
            h = hasil["lengan"][l][sub]; dk = h["dekomposisi"]; t = h["tetap"]
            print("== %s %s | plafon(sd_mc) %+.3f %s  cv %.2f | rho nyata %+.3f"
                  % (l, sub, h["plafon_kalibrasi_sempurna_sd_mc"]["rerata"],
                     h["plafon_kalibrasi_sempurna_sd_mc"]["p2_5_p97_5"], h["cv_sd_mc"],
                     h["rho_sd_mc_galat"]["T"]))
            print("   tetap: hat %+.3f %s  oracle8 %+.3f %s  plafon oracle8 %+.3f  plafon tetap_hat %+.3f"
                  % (t["rho_hat"]["T"], t["rho_hat"]["ci95"], t["rho_oracle_8titik"]["T"],
                     t["rho_oracle_8titik"]["ci95"], t["plafon_oracle_8titik"]["rerata"],
                     h["plafon_kalibrasi_sempurna_sd_tetap_hat"]["rerata"]))
            print("   dekomp: P!=R %.2f  var kem %.1f  var pil %.1f  rerata pil %+.2f | rho|kem|,galat %+.3f  rho|pil|,galat %+.3f | sd~|kem| %+.3f  sd~|pil| %+.3f | acuan hitung-csv med %.2f p95 %.2f"
                  % (dk["frac_pasangan_beda"], dk["var_kemiringan"], dk["var_pemilihan"],
                     dk["rerata_pemilihan"], dk["rho_abs_kemiringan_galat"]["T"],
                     dk["rho_abs_pemilihan_galat"]["T"], dk["rho_sd_mc_abs_kemiringan"]["T"],
                     dk["rho_sd_mc_abs_pemilihan"]["T"],
                     dk["selisih_acuan_hitung_vs_csv_median"], dk["selisih_acuan_hitung_vs_csv_p95"]))
    out = AKAR / "results" / "x1b-plafon-peringkat.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
