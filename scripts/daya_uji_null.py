"""Daya uji klaim null lewat pembagian berulang -- temuan A3 tinjauan 1 Nov 2026.

    python scripts/daya_uji_null.py

Masalah yang diperbaiki. Naskah melaporkan "rho = -0,001 atas 250 pasangan
citra-seed (p = 0,98)". Angka 250 itu BUKAN n efektif: ia 50 citra uji yang
sama dipakai ulang lima kali, sehingga p = 0,98 adalah p palsu. Dan
"+0,101 +- 0,093" dibaca seperti pernyataan presisi padahal +-0,093 hanyalah
simpangan baku 20 jalan yang tidak independen (4 varian x 5 seed) di atas 50
citra uji yang sama.

Yang dikerjakan di sini. Sepuluh pembagian ULANGAN ditarik ulang dengan
stratifikasi yang sama (`make_split.py --ulang 10`), satu model dilatih per
pembagian, dan tiap citra uji menyumbang SATU pengamatan dari model yang tidak
pernah melihatnya. Gabungannya memberi beberapa ratus citra uji yang
benar-benar independen, sehingga klaim null punya daya uji.

Interval dihitung dua cara, dan keduanya dilaporkan:

  Fisher   transformasi z = artanh(rho), SE = 1/sqrt(n-3), lalu dibalik.
           Sah untuk satu pembagian; dipakai per pembagian.
  bootstrap  penarikan ulang ATAS CITRA, 10 000 kali, pada kolam gabungan.
           Inilah yang dilaporkan sebagai hasil utama, sebab ia tidak
           mengandaikan bentuk sebaran rho.

Perhatikan apa yang TIDAK diklaim. Pembagian ulangan ini bukan k-fold: ia
penarikan ulang acak berstratifikasi, jadi satu citra dapat muncul di beberapa
set uji. Bootstrap atas citra menangani ketergantungan itu pada tingkat citra,
tetapi pengamatan dari citra yang sama pada dua pembagian berbeda tetap
berkorelasi. Karena itu n efektif dilaporkan sebagai JUMLAH CITRA UNIK, bukan
jumlah pengamatan.

Keluaran: results/daya-uji-null.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

T5T7 = AKAR / "results" / "t5t7"


def fisher(r: float, n: int, alfa: float = 0.05) -> tuple[float, float]:
    """Interval kepercayaan rho lewat transformasi z Fisher."""
    if n <= 4 or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    k = stats.norm.ppf(1 - alfa / 2)
    return float(np.tanh(z - k * se)), float(np.tanh(z + k * se))


def bootstrap_citra(nama, x, y, ulang: int = 10000,
                    rng=None) -> tuple[float, float, float]:
    """Bootstrap rho dengan penarikan ulang ATAS CITRA, bukan atas pengamatan.

    Citra yang terpilih menyumbang SELURUH pengamatannya, sehingga
    ketergantungan antar pengamatan dari citra yang sama tidak dihitung
    sebagai bukti tambahan.
    """
    rng = rng or np.random.default_rng(20261102)
    nama = np.asarray(nama)
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    unik = np.unique(nama)
    indeks = {u: np.flatnonzero(nama == u) for u in unik}
    keluar = np.empty(ulang)
    for b in range(ulang):
        pilih = rng.choice(unik, size=unik.size, replace=True)
        idx = np.concatenate([indeks[u] for u in pilih])
        keluar[b] = stats.spearmanr(x[idx], y[idx]).statistic
    keluar = keluar[np.isfinite(keluar)]
    return (float(np.percentile(keluar, 2.5)),
            float(np.percentile(keluar, 97.5)),
            float(keluar.std(ddof=1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ulang-bootstrap", type=int, default=10000)
    a = ap.parse_args()

    berkas = sorted(glob.glob(str(T5T7 / "ulang*-seed0.json")))
    if not berkas:
        raise SystemExit("belum ada results/t5t7/ulang*-seed0.json; "
                         "jalankan pelatihan pembagian ulangan lebih dulu")

    nama, sd, galat, acuan = [], [], [], []
    per_split = []
    for f in berkas:
        pc = json.loads(Path(f).read_text(encoding="utf-8"))["per_citra"]
        n = pc["nama"]
        s = np.array(pc["sd_mc"])[:, 0]
        g = np.abs(np.array(pc["sudut_pred"])
                   - np.array(pc["sudut_acuan"]))[:, 0]
        ac = np.array(pc["sudut_acuan"])[:, 0]
        r = stats.spearmanr(s, g)
        lo, hi = fisher(r.statistic, len(s))
        per_split.append({"berkas": Path(f).name, "n": len(s),
                          "rho": float(r.statistic), "p": float(r.pvalue),
                          "ci95_fisher": [lo, hi]})
        nama += list(n); sd += list(s); galat += list(g); acuan += list(ac)

    n_unik = len(set(nama))
    r_gab = stats.spearmanr(sd, galat)
    lo, hi, se_boot = bootstrap_citra(nama, sd, galat, a.ulang_bootstrap)
    r_kep = stats.spearmanr(sd, acuan)
    r_gal_kep = stats.spearmanr(galat, acuan)

    hasil = {
        "n_pembagian": len(berkas),
        "n_pengamatan": len(sd),
        "n_citra_unik": n_unik,
        "per_pembagian": per_split,
        "gabungan": {
            "rho_sd_vs_galat": float(r_gab.statistic),
            "p_naif": float(r_gab.pvalue),
            "ci95_bootstrap_atas_citra": [lo, hi],
            "se_bootstrap": se_boot,
            "rho_sd_vs_keparahan": float(r_kep.statistic),
            "rho_galat_vs_keparahan": float(r_gal_kep.statistic),
        },
        "catatan": ("p_naif memperlakukan tiap pengamatan sebagai independen "
                    "dan karena itu optimistis. Yang dipakai untuk menyimpulkan "
                    "adalah ci95_bootstrap_atas_citra."),
    }
    (AKAR / "results" / "daya-uji-null.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

    print("== Daya uji klaim null, %d pembagian ulangan" % len(berkas))
    print("   pengamatan %d | citra uji unik %d" % (len(sd), n_unik))
    print()
    print("   %-22s %4s %8s %8s %18s" % ("pembagian", "n", "rho", "p",
                                         "CI95 Fisher"))
    for d in per_split:
        print("   %-22s %4d %+8.3f %8.3f   [%+.3f, %+.3f]"
              % (d["berkas"], d["n"], d["rho"], d["p"],
                 d["ci95_fisher"][0], d["ci95_fisher"][1]))
    g = hasil["gabungan"]
    print()
    print("   GABUNGAN rho = %+.4f" % g["rho_sd_vs_galat"])
    print("   CI 95%% bootstrap atas citra: [%+.3f, %+.3f]  (SE %.3f)"
          % (g["ci95_bootstrap_atas_citra"][0],
             g["ci95_bootstrap_atas_citra"][1], g["se_bootstrap"]))
    print("   p naif (JANGAN dipakai menyimpulkan): %.3f" % g["p_naif"])
    print()
    print("   sd_MC    vs keparahan: rho = %+.3f" % g["rho_sd_vs_keparahan"])
    print("   galat    vs keparahan: rho = %+.3f" % g["rho_galat_vs_keparahan"])
    print()
    lo, hi = g["ci95_bootstrap_atas_citra"]
    if lo <= 0 <= hi:
        lebar = hi - lo
        print("   Bacaan: nol berada DI DALAM interval, lebarnya %.3f." % lebar)
        print("   Klaim 'tidak informatif' kini punya daya uji sebesar itu;")
        print("   korelasi di luar interval itulah yang dapat disingkirkan.")
    else:
        print("   Bacaan: nol berada DI LUAR interval -- sd_MC TERNYATA")
        print("   berhubungan dengan galat, dan hasil negatifnya tidak berdiri.")
    print("\ntersimpan: results/daya-uji-null.json")


if __name__ == "__main__":
    main()
