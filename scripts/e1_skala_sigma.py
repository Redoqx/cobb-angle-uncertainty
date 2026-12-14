"""E1 -- penskalaan sigma terkendali pada prediksi landmark yang tetap.

    conda run -n skoliosis python -I scripts/e1_skala_sigma.py
    conda run -n skoliosis python -I scripts/e1_skala_sigma.py --proses 12

Protokol: review/protokol_eksperimen_lanjutan_*.md Bagian 5; gerbang tafsir:
Gate C roadmap. Butuh cache dari scripts/e1_cache_prediksi.py.

RANCANGAN (ditetapkan sebelum hasil dilihat, 16 Nov 2026)

  Intervensi   P(t) = mu + k * sigma (.) eps(t), eps ~ N(0, I), pada ruang
               kanvas, lalu dipetakan ke piksel asli -- persis jalur
               `cuplik_sudut` naskah. mu, sigma, dan galat sudut titik TETAP;
               yang berubah hanya skala pencuplikan k.
  Grid         k = 0,25 0,50 0,75 1,00 1,25 1,50 2,00; T = 1000 per citra.
  CRN          Untuk tiap k generator dibuat ulang dari benih yang sama dengan
               eval naskah (seed + 1000 untuk set uji) dan citra dilalui
               dalam urutan yang sama, jadi eps identik di semua k. Akibatnya
               k = 1 HARUS mereproduksi `per_citra.sd_mc` di JSON naskah;
               itu diperiksa, dan skrip berhenti bila tidak.
  Lengan       utama: `dasar` (hetero, 5 seed). Pembanding: `plafon`,
               `p-resnet`, `m-dropout`, `m-ensemble`.
  Ukuran per k ρ(sd, galat sudut tetap) untuk utama/atas/bawah/tiga; ρ(sd,
               sudut acuan) untuk sudut utama (arah pembalikan); fraksi
               cuplikan sudut utama >= 89 derajat dan tepat 90; median sd;
               fraksi pindah cabang. Untuk sudut utama juga versi TANPA BATAS
               (maks |alpha_i - alpha_j|, sama dengan uji_skala_derau.py)
               dari cuplikan yang SAMA -- pemisah efek plafon dari efek skala.
  Ringkasan    T = rerata rho antar 5 seed; CI persentil 95% dari bootstrap
               2000 replikasi atas ID citra, indeks sama untuk semua k dan
               semua seed (benih 20261116).
  Tafsir       Gate C: perubahan rho yang berjalan bersama fraksi plafon adalah
               bukti KONSISTEN dengan peran geometri berbatas, bukan
               identifikasi sebab tunggal. k mengintervensi pencuplikan, bukan
               mutu prediksi landmark.

Keluaran: results/e1-skala-sigma.json
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.geometry.cobb import N_POINTS  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

CACHE = AKAR / "results" / "e1-cache"
T5 = AKAR / "results" / "t5t7"
GRID_K = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
LENGAN = ("dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble")
B, BENIH = 2000, 20261116
DEG = 180.0 / np.pi


def tanpa_batas(asli: np.ndarray) -> np.ndarray:
    """(n, 68, 2) -> sudut utama tak terlipat, sama dengan uji_skala_derau.ukur."""
    q = asli.reshape(-1, 17, 4, 2)
    v = (q[:, :, 1] + q[:, :, 3]) / 2 - (q[:, :, 0] + q[:, :, 2]) / 2
    a = np.arctan2(v[:, :, 1], v[:, :, 0]) * DEG
    return np.abs(a[:, :, None] - a[:, None, :]).max(axis=(1, 2))


def satu_lengan_seed(tugas):
    lengan, seed = tugas
    c = np.load(CACHE / ("%s-seed%d.npz" % (lengan, seed)), allow_pickle=False)
    mu, sg, balik = c["uji_mu"], c["uji_sigma"], c["uji_balik"]
    tinggi, cab_titik = c["uji_tinggi"], c["uji_cabang"]
    n_img = len(tinggi)
    out = {"sd": np.zeros((len(GRID_K), n_img, 3)),
           "sd_tb": np.zeros((len(GRID_K), n_img)),
           "plafon89": np.zeros((len(GRID_K), n_img)),
           "tepat90": np.zeros((len(GRID_K), n_img)),
           "cabang_beda": np.zeros((len(GRID_K), n_img))}
    for ik, k in enumerate(GRID_K):
        rng = np.random.default_rng(seed + 1000)      # CRN: sama untuk tiap k
        for i in range(n_img):
            m = np.asarray(mu[i], np.float64).reshape(N_POINTS, 2)
            sd = np.abs(np.asarray(sg[i], np.float64)).reshape(N_POINTS, 2)
            eps = rng.standard_normal((T_CUPLIKAN, N_POINTS, 2))
            kanvas = m[None] + k * sd[None] * eps
            asli = T.terapkan_titik(balik[i], kanvas.reshape(-1, 2)).reshape(
                T_CUPLIKAN, N_POINTS, 2)
            r = cobb_angles_batch(asli, float(tinggi[i]))
            sudut = np.stack([r["main"], r["upper"], r["lower"]], axis=1)
            out["sd"][ik, i] = sudut.std(axis=0, ddof=1)
            out["sd_tb"][ik, i] = tanpa_batas(asli).std(ddof=1)
            out["plafon89"][ik, i] = (r["main"] >= 89.0).mean()
            out["tepat90"][ik, i] = (r["main"] >= 90.0 - 1e-9).mean()
            out["cabang_beda"][ik, i] = (r["cabang"] != int(cab_titik[i])).mean()
    # Pemeriksaan CRN: k = 1 harus sama dengan sd_mc naskah.
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed)))
                                .read_text())["per_citra"]["sd_mc"])
    selisih = float(np.abs(out["sd"][GRID_K.index(1.0)] - ref).max())
    galat = np.abs(c["uji_sudut_pred"] - c["uji_sudut_acuan"])
    return lengan, seed, out, galat, c["uji_sudut_acuan"], selisih


def rho_baris(x, y):
    rx = rankdata(x, axis=-1); ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True); ry = ry - ry.mean(-1, keepdims=True)
    return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def T_dan_ci(x, y, idx):
    """x, y (5 seed, 50). T asli dan CI 95% dari bootstrap indeks citra idx (B, 50)."""
    T0 = float(rho_baris(x, y).mean())
    Tb = rho_baris(x[:, idx], y[:, idx]).mean(0)          # (B,)
    lo, hi = np.percentile(Tb, [2.5, 97.5])
    return {"T": T0, "ci95": [float(lo), float(hi)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()

    tugas = [(l, s) for l in LENGAN for s in range(5)]
    with Pool(a.proses) as pool:
        hasil_mentah = pool.map(satu_lengan_seed, tugas)

    gagal = [(l, s, d) for l, s, _, _, _, d in hasil_mentah if d > 1e-9]
    for l, s, d in gagal:
        print("PEMERIKSAAN CRN GAGAL: %s seed %d, selisih sd k=1 vs JSON %.3e" % (l, s, d))
    if gagal:
        raise SystemExit(1)
    print("Pemeriksaan CRN: k = 1 mereproduksi sd_mc naskah persis pada %d lengan-seed\n"
          % len(hasil_mentah))

    idx = np.random.default_rng(BENIH).integers(0, 50, size=(B, 50))
    per = {}
    for l, s, out, galat, acuan, _ in hasil_mentah:
        per.setdefault(l, {})[s] = (out, galat, acuan)

    ringkas = {"rancangan": {"grid_k": GRID_K, "T": T_CUPLIKAN, "B": B,
                             "benih_bootstrap": BENIH,
                             "crn": "rng(seed+1000) dibuat ulang per k"},
               "lengan": {}}
    for l in LENGAN:
        seeds = sorted(per[l])
        baris = []
        for ik, k in enumerate(GRID_K):
            sd = np.stack([per[l][s][0]["sd"][ik] for s in seeds])          # 5,50,3
            sdt = np.stack([per[l][s][0]["sd_tb"][ik] for s in seeds])      # 5,50
            g = np.stack([per[l][s][1] for s in seeds])                      # 5,50,3
            ac = np.stack([per[l][s][2][:, 0] for s in seeds])               # 5,50
            pf = np.stack([per[l][s][0]["plafon89"][ik] for s in seeds])
            tp = np.stack([per[l][s][0]["tepat90"][ik] for s in seeds])
            cb = np.stack([per[l][s][0]["cabang_beda"][ik] for s in seeds])
            baris.append({
                "k": k,
                "rho_galat": {"utama": T_dan_ci(sd[..., 0], g[..., 0], idx),
                              "atas": T_dan_ci(sd[..., 1], g[..., 1], idx),
                              "bawah": T_dan_ci(sd[..., 2], g[..., 2], idx),
                              "tiga": T_dan_ci(sd.mean(-1), g.mean(-1), idx)},
                "rho_galat_tanpa_batas_utama": T_dan_ci(sdt, g[..., 0], idx),
                "rho_acuan_utama": T_dan_ci(sd[..., 0], ac, idx),
                "rho_acuan_tanpa_batas_utama": T_dan_ci(sdt, ac, idx),
                "frac_plafon89_utama": float(pf.mean()),
                "frac_tepat90_utama": float(tp.mean()),
                "citra_jenuh_5pct": float((pf >= 0.05).mean(1).mean() * 50),
                "median_sd_utama": float(np.median(sd[..., 0])),
                "median_sd_tanpa_batas": float(np.median(sdt)),
                "frac_cabang_beda": float(cb.mean())})
        ringkas["lengan"][l] = baris

    for l in LENGAN:
        print("== %s" % l)
        print("  %5s | %-24s %-24s | %-24s | %7s %7s %6s | %6s %6s"
              % ("k", "rho(sd,galat) utama", "rho tanpa batas", "rho(sd,acuan) utama",
                 ">=89", "tepat90", "jenuh", "sd med", "cabang"))
        for r in ringkas["lengan"][l]:
            u, tb, ac = r["rho_galat"]["utama"], r["rho_galat_tanpa_batas_utama"], r["rho_acuan_utama"]
            print("  %5.2f | %+.3f [%+.3f,%+.3f]   %+.3f [%+.3f,%+.3f]   | %+.3f [%+.3f,%+.3f]   | %6.1f%% %6.1f%% %6.1f | %6.2f %5.1f%%"
                  % (r["k"], u["T"], *u["ci95"], tb["T"], *tb["ci95"], ac["T"], *ac["ci95"],
                     100 * r["frac_plafon89_utama"], 100 * r["frac_tepat90_utama"],
                     r["citra_jenuh_5pct"], r["median_sd_utama"], 100 * r["frac_cabang_beda"]))
        print()

    keluar = AKAR / "results" / "e1-skala-sigma.json"
    keluar.write_text(json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("ditulis", keluar.relative_to(AKAR))


if __name__ == "__main__":
    main()
