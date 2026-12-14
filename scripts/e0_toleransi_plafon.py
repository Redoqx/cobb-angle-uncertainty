"""E0 -- seberapa bergantung "fraksi di plafon" pada toleransi yang dipilih?

    conda run -n skoliosis python -I scripts/e0_toleransi_plafon.py

Tinjauan 16 Nov (M1) meminta definisi operasional "cuplikan mencapai batas
90 derajat" dan bukti bahwa angkanya bukan artefak toleransi. Keberatannya:
pada distribusi kontinu, peluang sebuah cuplikan TEPAT 90 derajat tidak besar
hanya karena keluarannya dibatasi 90.

Jawabannya bergantung pada rumus yang dipakai kode. `cobb_angles` menjepit
kosinus bertanda ke [0, 1] (src/geometry/cobb.py:122), bukan mengambil nilai
mutlaknya. Kosinus negatif menjadi 0, dan arccos(0) tepat 90 derajat. Jadi
massa cuplikan yang melewati 90 tidak terlipat balik melainkan MENUMPUK tepat
di 90,0: distribusinya campuran kontinu ditambah massa titik di plafon.
Kalau benar, fraksi pada ambang ">= 89" hampir seluruhnya berasal dari massa
titik itu, dan angkanya nyaris tidak berubah bila ambang dipersempit.

Rancangannya SAMA PERSIS dengan Tabel XII (scripts/mekanisme_pembalikan.py):
landmark acuan 50 citra uji, derau Gaussian isotropik px tetap, 400 cuplikan,
seed 20261102, urutan derau 10..80 sehingga aliran bilangan acaknya identik.
Kolom rho dicetak ulang sebagai pemeriksaan: harus sama dengan Tabel XII.

Keluaran: results/e0-toleransi-plafon.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.data.dataset import DatasetCobb  # noqa: E402
from src.geometry.cobb import cobb_angles  # noqa: E402
from scripts.train_baseline import tinggi_citra  # noqa: E402

# Ambang ditetapkan SEBELUM melihat hasil. "tepat" = massa titik di 90,0
# (toleransi 1e-9 derajat hanya untuk galat pembulatan arccos(0)).
AMBANG = (("tepat 90", 90.0 - 1e-9), (">= 89,9", 89.9), (">= 89,5", 89.5),
          (">= 89", 89.0), (">= 88", 88.0), (">= 85", 85.0))
TABEL_XII = {10: -0.044, 20: -0.231, 30: -0.424, 40: -0.749,
             50: -0.622, 60: -0.344, 80: -0.137}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--derau", type=float, nargs="+",
                    default=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0])
    ap.add_argument("--cuplikan", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261102)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
    titik, tinggi, acuan = [], [], []
    for t in range(len(ds)):
        b = ds[t]
        p = np.asarray(b["titik_asli"], np.float64)
        h = float(tinggi_citra(b["nama"]))
        titik.append(p); tinggi.append(h)
        acuan.append(cobb_angles(p, h)["main"])
    acuan = np.asarray(acuan)

    hasil = {"n_citra": len(ds), "cuplikan": a.cuplikan, "seed": a.seed,
             "rancangan": "Tabel XII: derau isotropik px tetap pada landmark acuan",
             "ambang": [n for n, _ in AMBANG], "derau": []}

    kepala = "  %5s %8s %8s | " % ("derau", "rho", "Tab.XII") + " ".join(
        "%9s" % n for n, _ in AMBANG) + " | %s" % "maks >90"
    print("Fraksi cuplikan sudut utama di plafon, rerata 50 citra uji (%)")
    print(kepala)
    print("  " + "-" * (len(kepala) - 2))
    for d in a.derau:
        sdv, per_citra, maks = [], [], 0.0
        for p, h in zip(titik, tinggi):
            s = np.array([cobb_angles(p + rng.normal(0.0, d, p.shape), h)["main"]
                          for _ in range(a.cuplikan)])
            sdv.append(float(np.std(s, ddof=1)))
            per_citra.append([float((s >= amb).mean()) for _, amb in AMBANG])
            maks = max(maks, float(s.max()))
        per_citra = np.asarray(per_citra)            # citra x ambang
        frac = per_citra.mean(axis=0)
        # Aturan "di bawah 5% cuplikan" yang dipakai IV-E, per ambang.
        n_bawah5 = (per_citra < 0.05).sum(axis=0)
        rho = float(spearmanr(acuan, sdv).statistic)
        hasil["derau"].append({
            "px": d, "rho_acuan_sd": rho,
            "rho_tabel_xii": TABEL_XII.get(int(d)),
            "fraksi_plafon": dict(zip(hasil["ambang"], map(float, frac))),
            "citra_di_bawah_5pct": dict(zip(hasil["ambang"], map(int, n_bawah5))),
            "sudut_maks": maks})
        ref = TABEL_XII.get(int(d))
        print("  %5.0f %+8.3f %8s | " % (d, rho, "%+.3f" % ref if ref is not None else "-")
              + " ".join("%8.1f%%" % (100 * f) for f in frac) + " | %.6f" % maks)

    print("\nCitra (dari 50) yang cuplikannya di plafon < 5%, per ambang")
    for r in hasil["derau"]:
        print("  %5.0f px: " % r["px"] + "  ".join(
            "%s=%d" % (k, v) for k, v in r["citra_di_bawah_5pct"].items()))

    # Pemeriksaan reproduksi: rho harus sama dengan Tabel XII sampai 3 desimal.
    beda = [r for r in hasil["derau"] if r["rho_tabel_xii"] is not None
            and round(r["rho_acuan_sd"], 3) != r["rho_tabel_xii"]]
    hasil["reproduksi_tabel_xii"] = not beda
    print("\nReproduksi rho Tabel XII: %s" % ("COCOK" if not beda else
          "BERBEDA pada %s px" % [r["px"] for r in beda]))

    keluar = AKAR / "results" / "e0-toleransi-plafon.json"
    keluar.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("ditulis", keluar.relative_to(AKAR))


if __name__ == "__main__":
    main()
