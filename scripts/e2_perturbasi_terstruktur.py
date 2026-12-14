"""E2 -- perturbasi terstruktur lawan independen pada dosis yang dicocokkan.

    conda run -n skoliosis python -I scripts/e2_perturbasi_terstruktur.py

Protokol: review/protokol_eksperimen_lanjutan_*.md Bagian 6. Menjawab M8
tinjauan 16 Nov (representasi kovarians diagonal). Butuh cache E1.

RANCANGAN (ditetapkan sebelum hasil dilihat, 16 Nov 2026)

  Titik tetap   mu dan sigma model dari cache, sudut titik dan galat TETAP.
                Yang berubah hanya STRUKTUR derau, pada dosis yang sama.
  Geometri      Kode resmi menghitung sudut dari 17 vektor vertebra
                kanan - kiri, kiri = (sudut0 + sudut2)/2, kanan = (sudut1 +
                sudut3)/2. Endplate e = pasangan titik (2e, 2e+1), kiri-kanan.
  Dosis         Per endplate, di piksel asli: d_e^2 = k^2 * rerata kedua
                titiknya dari tr(M diag(sigma^2) M^T), M = bagian linear
                affine balik. Itu adalah E||Delta||^2 per titik di bawah
                kondisi A, jadi semua kondisi berbagi perpindahan RMS
                per titik yang sama (dicek dari cuplikan).
  Kondisi
    A   independen: tiap koordinat ~ N(0, (k sigma)^2) di kanvas -- jalur
        naskah persis; k = 1 harus mereproduksi sd_mc (dicek).
    Bt  translasi rigid endplate: kedua titik digeser vektor sama
        ~ N(0, d_e^2/2 I). Kontrol negatif: orientasi tiap vektor vertebra
        tidak berubah sama sekali.
    Bv  translasi rigid vertebra (keempat titik), d_v dari rerata 4 titik.
    C   rotasi endplate pada titik tengahnya, phi ~ N(0, tau_e^2), panjang
        tetap; tau_e dari E[(L/2)^2 4 sin^2(phi/2)] = d_e^2, yakni
        tau^2 = -2 ln(1 - 2 d^2/L^2) (rasio dibatasi 0,95; jumlah yang
        dibatasi dicatat).
    D   rotasi dosis d^2/2 lalu translasi endplate dosis d^2/2.
  Protokol      penuh  = g resmi (argmax + cabang);
                tetap  = pasangan vertebra sudut utama dipilih SEKALI dari
                         mu, lalu sudut antara dua vektor itu per cuplikan
                         (jepitan resmi) -- diagnostik, bukan evaluasi resmi.
  Grid          k = 0,5; 1; 2. T = 1000. CRN: generator per kondisi dibuat
                ulang per k.
  Ukuran        rho(sd, galat) utama/atas/bawah/tiga (penuh), rho(sd_tetap,
                galat utama), rho(sd, sudut acuan utama), median sd, fraksi
                >= 89 derajat, fraksi pindah cabang. Selisih berpasangan
                C-A, D-A untuk rho utama dan tiga.
  Ringkasan     T = rerata rho 5 seed; CI persentil 95%, bootstrap 2000 ID
                citra (benih 20261116), indeks sama lintas kondisi.
  Tafsir        Bila C berbeda dari A, itu menunjukkan struktur perturbasi
                memengaruhi ukuran ketidakpastian; BUKAN bukti bahwa model
                kovarians yang dipelajari akan lebih baik.

Keluaran: results/e2-perturbasi-terstruktur.json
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
GRID_K = (0.5, 1.0, 2.0)
KONDISI = ("A", "Bt", "Bv", "C", "D")
LENGAN = ("dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble")
B, BENIH = 2000, 20261116
DEG = 180.0 / np.pi
RASIO_MAKS = 0.95
NOL = 1e-9


def vektor(asli):
    q = asli.reshape(asli.shape[0], 17, 4, 2)
    return (q[:, :, 1] + q[:, :, 3]) / 2 - (q[:, :, 0] + q[:, :, 2]) / 2


def sudut_pasangan(v, i, j):
    a, b = v[:, i], v[:, j]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.arccos(np.clip(np.nan_to_num(cos, nan=1.0), 0.0, 1.0)) * DEG


def rotasi_endplate(ep, phi):
    """ep (T, 34, 2, 2) titik kiri/kanan; phi (T, 34). Putar pada titik tengah."""
    m = ep.mean(axis=2, keepdims=True)
    r = ep - m
    c, s = np.cos(phi)[..., None], np.sin(phi)[..., None]
    x, y = r[..., 0], r[..., 1]
    return m + np.stack([c * x - s * y, s * x + c * y], axis=-1)


def satu_lengan_seed(tugas):
    lengan, seed = tugas
    c = np.load(CACHE / ("%s-seed%d.npz" % (lengan, seed)), allow_pickle=False)
    mu, sg, balik, tinggi = c["uji_mu"], c["uji_sigma"], c["uji_balik"], c["uji_tinggi"]
    cab_titik = c["uji_cabang"]
    n = len(tinggi)
    nk, nc = len(GRID_K), len(KONDISI)
    out = {"sd": np.zeros((nc, nk, n, 3)), "sd_tetap": np.zeros((nc, nk, n)),
           "plafon89": np.zeros((nc, nk, n)), "cabang_beda": np.zeros((nc, nk, n)),
           "msd": np.zeros((nc, nk, n))}
    dibatasi = 0
    for ik, k in enumerate(GRID_K):
        gen = {cd: np.random.default_rng(seed + 1000 if cd == "A" else seed + 5000 + 97 * ic)
               for ic, cd in enumerate(KONDISI)}
        for i in range(n):
            m = np.asarray(mu[i], np.float64).reshape(N_POINTS, 2)
            sd = np.abs(np.asarray(sg[i], np.float64)).reshape(N_POINTS, 2)
            M = np.asarray(balik[i], np.float64)[:, :2]
            mo = T.terapkan_titik(balik[i], m)                          # (68, 2)
            tr = (k ** 2) * ((M ** 2) @ (sd ** 2).T).sum(0)               # (68,)
            d2_e = tr.reshape(34, 2).mean(1)                              # (34,)
            d2_v = tr.reshape(17, 4).mean(1)                              # (17,)
            ep0 = mo.reshape(34, 2, 2)
            L = np.linalg.norm(ep0[:, 1] - ep0[:, 0], axis=-1)
            vt = vektor(mo[None])[0]
            ang = np.arccos(np.clip(np.nan_to_num(
                (vt @ vt.T) / np.outer(np.linalg.norm(vt, axis=1), np.linalg.norm(vt, axis=1)),
                nan=1.0), 0, 1))
            pi_ = int(np.argmax(ang.max(1))); pj = int(np.argmax(ang[pi_]))

            def tau(d2):
                nonlocal dibatasi
                rasio = 2 * d2 / L ** 2
                dibatasi += int((rasio > RASIO_MAKS).sum())
                return np.sqrt(-2 * np.log(1 - np.minimum(rasio, RASIO_MAKS)))

            for ic, cd in enumerate(KONDISI):
                g = gen[cd]
                if cd == "A":
                    eps = g.standard_normal((T_CUPLIKAN, N_POINTS, 2))
                    kanvas = m[None] + k * sd[None] * eps
                    asli = T.terapkan_titik(balik[i], kanvas.reshape(-1, 2)).reshape(
                        T_CUPLIKAN, N_POINTS, 2)
                elif cd == "Bt":
                    dl = g.standard_normal((T_CUPLIKAN, 34, 1, 2)) * np.sqrt(d2_e / 2)[None, :, None, None]
                    asli = (ep0[None] + dl).reshape(T_CUPLIKAN, N_POINTS, 2)
                elif cd == "Bv":
                    dl = g.standard_normal((T_CUPLIKAN, 17, 1, 2)) * np.sqrt(d2_v / 2)[None, :, None, None]
                    asli = (mo.reshape(17, 4, 2)[None] + dl).reshape(T_CUPLIKAN, N_POINTS, 2)
                elif cd == "C":
                    phi = g.standard_normal((T_CUPLIKAN, 34)) * tau(d2_e)[None]
                    asli = rotasi_endplate(np.broadcast_to(ep0, (T_CUPLIKAN, 34, 2, 2)),
                                           phi).reshape(T_CUPLIKAN, N_POINTS, 2)
                else:  # D
                    phi = g.standard_normal((T_CUPLIKAN, 34)) * tau(d2_e / 2)[None]
                    ep = rotasi_endplate(np.broadcast_to(ep0, (T_CUPLIKAN, 34, 2, 2)), phi)
                    dl = g.standard_normal((T_CUPLIKAN, 34, 1, 2)) * np.sqrt(d2_e / 4)[None, :, None, None]
                    asli = (ep + dl).reshape(T_CUPLIKAN, N_POINTS, 2)
                r = cobb_angles_batch(asli, float(tinggi[i]))
                s3 = np.stack([r["main"], r["upper"], r["lower"]], axis=1)
                # sd < 1e-9 derajat adalah derau titik mengambang (translasi
                # rigid tidak mengubah orientasi sama sekali); dinolkan supaya
                # rho atas derau numerik tidak terbaca sebagai sinyal.
                s_ = s3.std(axis=0, ddof=1)
                out["sd"][ic, ik, i] = np.where(s_ < NOL, 0.0, s_)
                st = sudut_pasangan(vektor(asli), pi_, pj).std(ddof=1)
                out["sd_tetap"][ic, ik, i] = 0.0 if st < NOL else st
                out["plafon89"][ic, ik, i] = (r["main"] >= 89.0).mean()
                out["cabang_beda"][ic, ik, i] = (r["cabang"] != int(cab_titik[i])).mean()
                out["msd"][ic, ik, i] = (((asli - mo[None]) ** 2).sum(-1).mean()
                                         / max(tr.mean(), 1e-12))
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed))).read_text())
                     ["per_citra"]["sd_mc"])
    selisih = float(np.abs(out["sd"][0, GRID_K.index(1.0)] - ref).max())
    galat = np.abs(c["uji_sudut_pred"] - c["uji_sudut_acuan"])
    return lengan, seed, out, galat, c["uji_sudut_acuan"], selisih, dibatasi


def rho_baris(x, y):
    rx = rankdata(x, axis=-1); ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True); ry = ry - ry.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def rho_boot(x, y, idx):
    return rho_baris(x[:, idx], y[:, idx]).mean(0)          # (B,)


def T_ci(x, y, idx):
    t0 = float(rho_baris(x, y).mean())
    tb = rho_boot(x, y, idx)
    if not np.isfinite(t0) or np.isnan(tb).mean() > 0.5:
        return {"T": None, "ci95": None, "catatan": "sd konstan, rho tak terdefinisi"}
    lo, hi = np.percentile(tb, [2.5, 97.5])
    return {"T": t0, "ci95": [float(lo), float(hi)]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    tugas = [(l, s) for l in LENGAN for s in range(5)]
    with Pool(a.proses) as pool:
        mentah = pool.map(satu_lengan_seed, tugas)
    gagal = [(l, s, d) for l, s, _, _, _, d, _ in mentah if d > 1e-9]
    for l, s, d in gagal:
        print("PEMERIKSAAN CRN GAGAL: %s seed %d selisih %.3e" % (l, s, d))
    if gagal:
        raise SystemExit(1)
    print("Pemeriksaan: kondisi A, k = 1 mereproduksi sd_mc naskah persis (%d lengan-seed)"
          % len(mentah))
    print("Endplate dengan rasio dosis dibatasi: %d\n" % sum(m[6] for m in mentah))

    idx = np.random.default_rng(BENIH).integers(0, 50, size=(B, 50))
    per = {}
    for l, s, out, galat, acuan, _, _ in mentah:
        per.setdefault(l, {})[s] = (out, galat, acuan)

    hasil = {"rancangan": {"grid_k": GRID_K, "kondisi": KONDISI, "T": T_CUPLIKAN,
                           "B": B, "benih": BENIH, "rasio_maks": RASIO_MAKS},
             "lengan": {}}
    for l in LENGAN:
        S = sorted(per[l])
        g = np.stack([per[l][s][1] for s in S])                       # 5,50,3
        ac = np.stack([per[l][s][2][:, 0] for s in S])
        ambil = lambda kunci: np.stack([per[l][s][0][kunci] for s in S])   # 5,...
        sd, sdt = ambil("sd"), ambil("sd_tetap")
        pf, cb, msd = ambil("plafon89"), ambil("cabang_beda"), ambil("msd")
        blok = {}
        for ic, cd in enumerate(KONDISI):
            baris = []
            for ik, k in enumerate(GRID_K):
                x = sd[:, ic, ik]                                       # 5,50,3
                baris.append({
                    "k": k,
                    "rho_galat": {"utama": T_ci(x[..., 0], g[..., 0], idx),
                                  "atas": T_ci(x[..., 1], g[..., 1], idx),
                                  "bawah": T_ci(x[..., 2], g[..., 2], idx),
                                  "tiga": T_ci(x.mean(-1), g.mean(-1), idx)},
                    "rho_galat_tetap_utama": T_ci(sdt[:, ic, ik], g[..., 0], idx),
                    "rho_acuan_utama": T_ci(x[..., 0], ac, idx),
                    "median_sd": [float(np.median(x[..., j])) for j in range(3)],
                    "median_sd_tetap": float(np.median(sdt[:, ic, ik])),
                    "maks_sd": [float(x[..., j].max()) for j in range(3)],
                    "frac_citra_sd_utama_nol": float((x[..., 0] == 0).mean()),
                    "frac_plafon89": float(pf[:, ic, ik].mean()),
                    "frac_cabang_beda": float(cb[:, ic, ik].mean()),
                    "dosis_relatif_A": float(msd[:, ic, ik].mean())})
            blok[cd] = baris
        selisih = {}
        ik1 = GRID_K.index(1.0)
        for cd in ("C", "D"):
            ic = KONDISI.index(cd)
            selisih[cd + "-A"] = {}
            for v, fx, fy in (("utama", lambda z: z[..., 0], g[..., 0]),
                              ("tiga", lambda z: z.mean(-1), g.mean(-1)),
                              ("tetap_utama", None, g[..., 0])):
                if fx is None:
                    xa, xc = sdt[:, 0, ik1], sdt[:, ic, ik1]
                else:
                    xa, xc = fx(sd[:, 0, ik1]), fx(sd[:, ic, ik1])
                d0 = float(rho_baris(xc, fy).mean() - rho_baris(xa, fy).mean())
                db = rho_boot(xc, fy, idx) - rho_boot(xa, fy, idx)
                lo, hi = np.percentile(db, [2.5, 97.5])
                selisih[cd + "-A"][v] = {"selisih": d0, "ci95": [float(lo), float(hi)]}
        hasil["lengan"][l] = {"kondisi": blok, "selisih_k1": selisih}

    f = lambda r: "   n/a          " if r["T"] is None else "%+.3f [%+.2f,%+.2f]" % (r["T"], *r["ci95"])
    for l in LENGAN:
        print("== %s" % l)
        print("  %-3s %4s | %-22s %-22s %-22s | %-22s | %6s %6s %6s %6s"
              % ("kon", "k", "rho galat utama", "rho galat tiga", "rho tetap utama",
                 "rho acuan utama", "sd med", ">=89", "cabang", "dosis"))
        for cd in KONDISI:
            for r in hasil["lengan"][l]["kondisi"][cd]:
                print("  %-3s %4.1f | %-22s %-22s %-22s | %-22s | %6.2f %5.1f%% %5.1f%% %6.3f"
                      % (cd, r["k"], f(r["rho_galat"]["utama"]), f(r["rho_galat"]["tiga"]),
                         f(r["rho_galat_tetap_utama"]), f(r["rho_acuan_utama"]),
                         r["median_sd"][0], 100 * r["frac_plafon89"],
                         100 * r["frac_cabang_beda"], r["dosis_relatif_A"]))
        for kk, v in hasil["lengan"][l]["selisih_k1"].items():
            print("  selisih %s (k=1): " % kk + "  ".join(
                "%s %+.3f [%+.3f,%+.3f]" % (n_, e["selisih"], *e["ci95"]) for n_, e in v.items()))
        print()

    keluar = AKAR / "results" / "e2-perturbasi-terstruktur.json"
    keluar.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ditulis", keluar.relative_to(AKAR))


if __name__ == "__main__":
    main()
