"""X1 -- kontrol positif: sigma ORACLE dirambatkan lewat jalur yang sama persis.

    conda run -n skoliosis python -I scripts/x1_kontrol_oracle.py --proses 12

PERTANYAAN. E1 dan E2 menyingkirkan skala, batas, struktur derau, argmax, dan
cabang; yang tersisa "informasi di dalam sigma-hat". Itu kesimpulan
eliminasi. Kontrol positif ini menanyakan: kalau sigma per landmark MEMUAT
informasi galat, apakah perambatan Monte Carlo + rumus resmi meneruskannya
menjadi sebaran sudut yang memeringkat galat sudut? Bila ya, jalurnya mampu
dan kegagalan terletak pada sigma-hat. Bila tidak, jalurnya sendiri buta.

RANCANGAN (ditetapkan sebelum hasil dilihat)

  Tetap       mu-hat, sudut titik, galat sudut, eps (CRN: benih naskah,
              kal rng(seed), uji rng(seed+1000)); hanya sigma yang diganti.
  Varian      galat kanvas e = mu-hat - acuan_kanvas (per koordinat).
    hat              sigma-hat apa adanya (harus = sd_mc naskah pada uji)
    oracle_aniso     |e| per koordinat
    oracle_iso       ||e|| / sqrt2 per landmark, kedua koordinat
    oracle_skalar    RMS(e) citra itu, sama untuk ke-68 landmark
    hat_pola_oracle_besar   pola sigma-hat dalam citra, besaran per citra = oracle
    oracle_pola_hat_besar   pola oracle dalam citra, besaran per citra = sigma-hat
    konstan          satu nilai untuk semua landmark semua citra (geometri saja)
    oracle_aniso_penuh      |e| tanpa penyamaan dosis
  Dosis       semua varian kecuali `hat` dan `oracle_aniso_penuh` diskalakan
              satu faktor global per lengan-seed sehingga RMS sigma atas
              150 citra x 68 x 2 = RMS sigma-hat. Kejenuhan plafon jadi
              sebanding; peringkat antar citra tidak disentuh faktor global.
  Ukuran      rho(sd utama, galat utama), rho(sd rerata 3, galat rerata 3),
              rho(sd utama, sudut acuan), fraksi cuplikan >= 89, median sd.
              Subset uji (n = 50, sama dengan naskah) dan gabung (n = 150).
              Selisih berpasangan tiap varian - hat, indeks bootstrap sama.
  Bootstrap   B = 2000 atas ID citra, indeks sama lintas varian dan seed.
  Tafsir      Oracle tidak dapat dipakai saat inferensi; ini uji KEMAMPUAN
              jalur, bukan metode. Hibrida memisahkan "besaran per citra"
              dari "alokasi antar landmark dalam citra".

Keluaran: results/x1-kontrol-oracle.json (tanpa landmark).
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
    LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, muat, rng_citra, selisih_ci)
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402

T5 = AKAR / "results" / "t5t7"
VARIAN = ("hat", "oracle_aniso", "oracle_iso", "oracle_skalar",
          "hat_pola_oracle_besar", "oracle_pola_hat_besar", "konstan",
          "oracle_aniso_penuh")


def rms(a, ax=None):
    return np.sqrt((a ** 2).mean(axis=ax))


def sigma_varian(d) -> dict:
    sh = np.abs(d["sigma"])                               # (n,68,2)
    e = d["mu"] - d["ref_kanvas"]
    n = len(sh)
    r_hat = rms(sh.reshape(n, -1), 1)[:, None, None]       # per citra
    r_or = rms(e.reshape(n, -1), 1)[:, None, None]
    v = {
        "hat": sh,
        "oracle_aniso": np.abs(e),
        "oracle_iso": np.repeat(np.linalg.norm(e, axis=-1, keepdims=True) / np.sqrt(2), 2, -1),
        "oracle_skalar": np.broadcast_to(r_or, sh.shape).copy(),
        "hat_pola_oracle_besar": sh / r_hat * r_or,
        "oracle_pola_hat_besar": np.abs(e) / r_or * r_hat,
        "konstan": np.ones_like(sh),
        "oracle_aniso_penuh": np.abs(e),
    }
    target = rms(sh)
    for k in v:
        if k not in ("hat", "oracle_aniso_penuh"):
            v[k] = v[k] * (target / rms(v[k]))
    return v


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    sv = sigma_varian(d)
    n = len(d["nama"])
    out = {k: {"sd": np.zeros((n, 3)), "p89": np.zeros(n)} for k in VARIAN}
    gen = rng_citra(seed)
    for i in range(n):
        rng = next(gen)
        eps = rng.standard_normal((T_CUPLIKAN, 68, 2))   # satu eps, semua varian
        m = d["mu"][i]
        for k in VARIAN:
            kanvas = m[None] + sv[k][i][None] * eps
            asli = T.terapkan_titik(d["balik"][i], kanvas.reshape(-1, 2)).reshape(
                T_CUPLIKAN, 68, 2)
            r = cobb_angles_batch(asli, float(d["tinggi"][i]))
            s = np.stack([r["main"], r["upper"], r["lower"]], 1)
            out[k]["sd"][i] = s.std(0, ddof=1)
            out[k]["p89"][i] = (r["main"] >= 89.0).mean()
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed))).read_text())
                     ["per_citra"]["sd_mc"])
    cek = float(np.abs(out["hat"]["sd"][100:] - ref).max())
    galat = np.abs(d["sudut_pred"] - d["sudut_acuan"])
    return lengan, seed, out, galat, d["sudut_acuan"][:, 0], cek


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in SEED])
    cek = max(m[5] for m in mentah)
    print("Pemeriksaan: sd varian `hat` pada uji vs sd_mc naskah, selisih maks %.2e" % cek)
    if cek > 1e-9:
        raise SystemExit("CRN tidak mereproduksi naskah")

    per = {}
    for l, s, out, g, ac, _ in mentah:
        per.setdefault(l, {})[s] = (out, g, ac)
    hasil = {"rancangan": {"varian": VARIAN, "T": T_CUPLIKAN, "B": 2000,
                           "dosis": "RMS sigma disamakan dengan sigma-hat per lengan-seed",
                           "pemeriksaan_sd_mc_maks": cek},
             "lengan": {}}
    for l in LENGAN:
        hl = {}
        for sub, sl in SUBSET.items():
            idx = indeks_bootstrap(sl.stop - sl.start)
            g = np.stack([per[l][s][1][sl] for s in SEED])           # 5,n,3
            ac = np.stack([per[l][s][2][sl] for s in SEED])
            sd = {k: np.stack([per[l][s][0][k]["sd"][sl] for s in SEED]) for k in VARIAN}
            hs = {}
            for k in VARIAN:
                hs[k] = {
                    "rho_galat_utama": T_ci(sd[k][..., 0], g[..., 0], idx),
                    "rho_galat_tiga": T_ci(sd[k].mean(-1), g.mean(-1), idx),
                    "rho_acuan_utama": T_ci(sd[k][..., 0], ac, idx),
                    "frac_plafon89": round(float(np.mean([per[l][s][0][k]["p89"][sl]
                                                          for s in SEED])), 4),
                    "median_sd_utama": round(float(np.median(sd[k][..., 0])), 3),
                }
                if k != "hat":
                    hs[k]["selisih_vs_hat_utama"] = selisih_ci(
                        sd[k][..., 0], g[..., 0], sd["hat"][..., 0], g[..., 0], idx)
            hs["_rho_galat_acuan_utama"] = T_ci(g[..., 0], ac, idx)
            hl[sub] = hs
        hasil["lengan"][l] = hl

    for l in LENGAN:
        for sub in SUBSET:
            h = hasil["lengan"][l][sub]
            print("== %s, %s (rho galat-keparahan %+.3f)"
                  % (l, sub, h["_rho_galat_acuan_utama"]["T"]))
            for k in VARIAN:
                r = h[k]
                print("  %-24s galat %+.3f [%+.3f,%+.3f]  tiga %+.3f  acuan %+.3f  >=89 %5.1f%%  sd %5.2f"
                      % (k, r["rho_galat_utama"]["T"], *r["rho_galat_utama"]["ci95"],
                         r["rho_galat_tiga"]["T"], r["rho_acuan_utama"]["T"],
                         100 * r["frac_plafon89"], r["median_sd_utama"]))
    out = AKAR / "results" / "x1-kontrol-oracle.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
