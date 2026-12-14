"""Urutan dosis galat landmark antar-lengan, dan saingannya -- T9.

    python scripts/dosis_lengan.py

Ramalan yang diuji. Kurva dosis T7 (`mekanisme_pembalikan.py`) menyatakan
bahwa pada rezim 50-60 px, MENURUNKAN galat landmark seharusnya membuat
pembalikan tanda rho(sigma, galat sudut) terukur LEBIH KUAT, yakni lebih
negatif. Ramalan itu diuji di sini atas lengan-lengan yang semuanya dilatih
di SATU mesin dengan SATU revisi kode, memakai TIGA sumber ketidakpastian
yang berbeda.

Dua hal yang dikerjakan skrip ini, dan keduanya harus dilaporkan bersama:

  1. Urutan dosis. Spearman antara galat landmark tingkat-lengan dan rho
     tingkat-lengan. Angka TINGKAT-LENGAN inilah yang dipakai menyimpulkan;
     angka tingkat-jalan juga dicetak tetapi p-nya optimistis, sebab jalan di
     dalam satu lengan bukan undian bebas.
  2. Penjelasan saingan: saturasi lantai log-varians
     (`saturasi_jepitan.py`). Atas lengan berkepala hetero ia memeringkat rho
     sama baiknya, DAN ia tidak berkorelasi dengan galat landmark. Jadi
     keduanya peramal yang nyaris ortogonal dan data ini tidak dapat
     memisahkannya. Skrip melaporkan keduanya; ia tidak memilih.

Diskriminan yang penting. `m-ensemble` (sebaran antar-anggota) dan
`m-dropout` (MC dropout) TIDAK melewati jepitan log-varians sama sekali.
Kalau rho negatif semata gejala sigma terpotong di lantai, kedua lengan itu
harus sama-sama negatif kuat. Yang mereka berikan dicetak terpisah.

Catatan n yang tidak boleh dilewatkan:

  * n tingkat-lengan kecil (lima lengan). Untuk n <= 6, p Spearman dihitung
    EKSAK lewat permutasi, sebab p asimtotik `scipy` menyesatkan di sana --
    pada n = 4 dengan peringkat sempurna ia melaporkan p = 0,000 padahal p
    eksaknya 2/24 = 0,083.
  * Kelima baris `m-ensemble` memakai EMPAT anggota yang sama dan hanya
    berbeda seed pencuplikan MC. Simpangan bakunya bukan sebaran pelatihan,
    dan uji berpasangan atasnya tidak sah. Ia dipakai sebagai SATU titik.
  * `m-kurasi` diukur terhadap acuan label yang berbeda, jadi galat landmark
    maupun galat sudutnya tidak berada pada sumbu-x yang sama. Ia dikeluarkan
    dari urutan dosis dan dilaporkan tersendiri.

Keluaran: results/dosis-lengan.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# lengan, sumber sigma, anotasi acuan, melewati jepitan log-var?
LENGAN = (("m-ensemble", "sebaran 4 anggota", "asli", False),
          ("p-resnet", "kepala hetero", "asli", True),
          ("dasar", "kepala hetero", "asli", True),
          ("plafon", "kepala hetero", "asli", True),
          ("m-dropout", "MC dropout", "asli", False),
          ("m-kurasi", "kepala hetero", "terkurasi", True))
# Urutan dosis hanya sah pada sumbu-x yang sama, jadi acuan terkurasi keluar.
DOSIS = tuple(t for t, _, anot, _ in LENGAN if anot == "asli")


def baca(tag: str | None, n: int = 5) -> list[dict]:
    out = []
    for s in range(n):
        nama = "seed%d.json" % s if tag is None else "%s-seed%d.json" % (tag, s)
        f = AKAR / "results/t5t7" / nama
        if f.exists():
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def rho_dari(d: dict) -> float:
    return float(d["korelasi"]["sudut_utama"]["spearman"])


def spearman_eksak(x, y) -> tuple[float, float, str]:
    """Spearman dengan p permutasi eksak bila n kecil; p asimtotik bila besar.

    p yang dikembalikan DUA SISI. Untuk n kecil, p asimtotik `scipy` jauh
    terlalu kecil: pada n = 5 dengan rho = +0,900 ia melaporkan 0,037
    sementara p eksaknya 10/120 = 0,083, dan pada n = 4 dengan peringkat
    sempurna ia melaporkan 0,000 sementara p eksaknya 2/24 = 0,083. Yang
    dikutip naskah harus yang eksak.
    """
    r = float(stats.spearmanr(x, y).statistic)
    n = len(x)
    if n > 8:
        return r, float(stats.spearmanr(x, y).pvalue), "asimtotik"
    y = np.asarray(y, float)
    nol = np.array([stats.spearmanr(x, [y[i] for i in perm]).statistic
                    for perm in itertools.permutations(range(n))], float)
    p2 = float(np.mean(np.abs(nol) >= abs(r) - 1e-12))
    p1 = float(np.mean(nol >= r - 1e-12) if r >= 0
               else np.mean(nol <= r + 1e-12))
    return r, p2, ("eksak dua sisi, %d permutasi; satu sisi %.4f"
                   % (nol.size, p1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=AKAR / "results/dosis-lengan.json")
    ap.add_argument("--saturasi", type=Path,
                    default=AKAR / "results/saturasi-jepitan.json")
    arg = ap.parse_args()

    hasil: dict = {"per_lengan": {}, "catatan": {}}
    print("%-12s %-18s %-10s %-6s %-16s %-20s %s"
          % ("lengan", "sumber sigma", "anotasi", "jepit", "galat landmark",
             "rho(sd,galat utama)", "n jalan"))
    jalan_lm, jalan_rho, jalan_tag = [], [], []
    for tag, sumber, anot, jepit in LENGAN:
        r = baca(tag)
        if not r:
            print("%-12s BELUM ADA HASIL" % tag)
            continue
        lm = np.array([d["galat_landmark_px"] for d in r])
        rh = np.array([rho_dari(d) for d in r])
        hasil["per_lengan"][tag] = {
            "sumber_sigma": sumber, "anotasi": anot,
            "lewat_jepitan_log_var": jepit, "n_jalan": len(r),
            "galat_landmark_px": [float(lm.mean()),
                                  float(lm.std(ddof=1)) if len(lm) > 1 else 0.0],
            "rho_sudut_utama": [float(rh.mean()),
                                float(rh.std(ddof=1)) if len(rh) > 1 else 0.0]}
        print("%-12s %-18s %-10s %-6s %6.2f +- %-7.2f %+.3f +- %-12.3f %d"
              % (tag, sumber, anot, "ya" if jepit else "TIDAK", lm.mean(),
                 lm.std(ddof=1) if len(lm) > 1 else 0.0, rh.mean(),
                 rh.std(ddof=1) if len(rh) > 1 else 0.0, len(r)))
        if anot == "asli":
            jalan_lm += list(lm)
            jalan_rho += list(rh)
            jalan_tag += [tag] * len(lm)

    # --- 1. urutan dosis tingkat-lengan ------------------------------------
    pakai = [t for t in DOSIS if t in hasil["per_lengan"]]
    X = [hasil["per_lengan"][t]["galat_landmark_px"][0] for t in pakai]
    Y = [hasil["per_lengan"][t]["rho_sudut_utama"][0] for t in pakai]
    r, p, cara = spearman_eksak(X, Y)
    pr, pp = stats.pearsonr(X, Y)
    print("\n=== 1. urutan dosis, TINGKAT LENGAN (yang dipakai menyimpulkan) ===")
    print("  n = %d lengan: %s" % (len(pakai), ", ".join(pakai)))
    print("  spearman = %+.3f (p = %.4f, %s)   pearson = %+.3f (p = %.4f)"
          % (r, p, cara, pr, pp))
    print("  peringkat galat landmark: %s"
          % [pakai[i] for i in np.argsort(X)])
    print("  peringkat rho           : %s"
          % [pakai[i] for i in np.argsort(Y)])
    hasil["dosis_tingkat_lengan"] = {
        "lengan": pakai, "n": len(pakai), "spearman": r, "p": p, "cara_p": cara,
        "pearson": float(pr), "p_pearson": float(pp)}

    rj, pj, caraj = spearman_eksak(jalan_lm, jalan_rho)
    print("\n=== tingkat JALAN, hanya sebagai pembanding ===")
    print("  n = %d jalan  spearman = %+.3f (p = %.4f, %s)"
          % (len(jalan_lm), rj, pj, caraj))
    print("  p ini OPTIMISTIS: jalan dalam satu lengan bukan undian bebas.")
    hasil["dosis_tingkat_jalan"] = {"n": len(jalan_lm), "spearman": rj,
                                    "p": pj, "catatan": "p optimistis"}

    # --- diskriminan bebas jepitan -----------------------------------------
    bebas = [t for t, v in hasil["per_lengan"].items()
             if not v["lewat_jepitan_log_var"]]
    print("\n=== apakah rho negatif menuntut kepala log-var? ===")
    for t in bebas:
        print("  %-12s rho = %+.3f   (tidak melewati jepitan sama sekali)"
              % (t, hasil["per_lengan"][t]["rho_sudut_utama"][0]))
    if len(bebas) == 2:
        d = abs(hasil["per_lengan"][bebas[0]]["rho_sudut_utama"][0]
                - hasil["per_lengan"][bebas[1]]["rho_sudut_utama"][0])
        print("  selisihnya %.3f: kalau jepitan penyebabnya, keduanya harus "
              "sama-sama negatif kuat." % d)
        hasil["catatan"]["selisih_rho_lengan_bebas_jepitan"] = float(d)

    # --- 2. penjelasan saingan: saturasi lantai ----------------------------
    print("\n=== 2. penjelasan saingan: saturasi lantai log-varians ===")
    if not arg.saturasi.exists():
        print("  %s belum ada -- jalankan scripts/saturasi_jepitan.py dulu."
              % arg.saturasi)
    else:
        sat = json.loads(arg.saturasi.read_text(encoding="utf-8"))["per_lengan"]
        hetero = [t for t, v in hasil["per_lengan"].items()
                  if v["lewat_jepitan_log_var"] and t in sat]
        F = [sat[t]["frac_bawah_lantai_rerata"] for t in hetero]
        R = [hasil["per_lengan"][t]["rho_sudut_utama"][0] for t in hetero]
        L = [hasil["per_lengan"][t]["galat_landmark_px"][0] for t in hetero]
        for t, f, rr in sorted(zip(hetero, F, R), key=lambda z: z[1]):
            print("  %-12s di bawah lantai %5.1f%%   rho %+.3f"
                  % (t, 100 * f, rr))
        r2, p2, cara2 = spearman_eksak(F, R)
        r3, p3, cara3 = spearman_eksak(F, L)
        print("  saturasi lantai lawan rho            : spearman %+.3f "
              "(p = %.4f, %s, n = %d lengan hetero)" % (r2, p2, cara2, len(hetero)))
        print("  saturasi lantai lawan galat landmark : spearman %+.3f "
              "(p = %.4f, %s)" % (r3, p3, cara3))
        print("  -> kalau yang kedua mendekati nol, dua peramal ini nyaris")
        print("     ortogonal dan data ini TIDAK dapat memisahkannya.")
        hasil["saingan_saturasi_lantai"] = {
            "lengan": hetero, "frac_bawah_lantai": [float(x) for x in F],
            "lawan_rho": {"spearman": r2, "p": p2, "cara_p": cara2},
            "lawan_galat_landmark": {"spearman": r3, "p": p3, "cara_p": cara3}}

    # --- lengan terkurasi, di luar sumbu ------------------------------------
    if "m-kurasi" in hasil["per_lengan"]:
        v = hasil["per_lengan"]["m-kurasi"]
        print("\n=== lengan terkurasi: DI LUAR sumbu dosis ===")
        print("  %6.2f px, rho %+.3f -- acuan landmark DAN acuan sudutnya "
              "berbeda, jadi ia bukan titik pada sumbu-x yang sama."
              % (v["galat_landmark_px"][0], v["rho_sudut_utama"][0]))

    arg.json.parent.mkdir(parents=True, exist_ok=True)
    arg.json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("\ntertulis: %s" % arg.json)


if __name__ == "__main__":
    main()
