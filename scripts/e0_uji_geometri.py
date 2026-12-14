"""E0 -- uji unit kasus tepi rumus sudut Cobb, skalar dan batch.

    conda run -n skoliosis python -I scripts/e0_uji_geometri.py

Melengkapi empat uji diri `src/geometry/cobb.py` (tulang lurus, rotasi global,
penukaran urutan) dengan kasus yang diminta protokol E0
(review/protokol_eksperimen_lanjutan_cobb_angle.md Bagian 4):

  1. selisih kemiringan 0, 45, 89, 90, 91, 120, 180 derajat antara dua
     vertebra -- di atas 90 rumus resmi harus MENJEPIT ke tepat 90,
     sedangkan versi nilai mutlak (Persamaan (1) naskah lama) melipat;
  2. vertebra degenerat: endplate panjang nol (keempat titik berimpit);
  3. kesetaraan `cobb_angles` (skalar) dan `cobb_angles_batch` pada semua
     kasus di atas, termasuk pilihan cabang;
  4. presisi: masukan float32 lawan float64.

Bentuk uji: tulang belakang sintetis 17 vertebra, semua mendatar kecuali satu
vertebra yang diputar sebesar `delta`. Sudut utama yang benar adalah sudut
antar-garis delta, dijepit ke [0, 90].

Keluar dengan kode 1 bila satu uji gagal.
"""
from __future__ import annotations

import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402

from src.geometry.cobb import N_VERTEBRA, cobb_angles  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402

TINGGI = 2000.0
LEBAR_VERT, TINGGI_VERT, JARAK = 80.0, 40.0, 100.0


def tulang(delta_deg: float, indeks: int = 8, degenerat: int | None = None) -> np.ndarray:
    """68 x 2, tata AASCE (kiri-atas, kanan-atas, kiri-bawah, kanan-bawah)."""
    pts = []
    for v in range(N_VERTEBRA):
        cx, cy = 500.0, 200.0 + v * JARAK
        sudut = np.radians(delta_deg) if v == indeks else 0.0
        c, s = np.cos(sudut), np.sin(sudut)
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            x, y = dx * LEBAR_VERT / 2, dy * TINGGI_VERT / 2
            if degenerat is not None and v == degenerat:
                x, y = 0.0, 0.0
            pts.append((cx + c * x - s * y, cy + s * x + c * y))
    return np.asarray(pts, np.float64)


def harapan_jepit(delta: float) -> float:
    """Sudut antar-vektor berarah, lalu kosinus dijepit ke [0, 1]."""
    return min(abs(delta) % 360.0, 90.0) if abs(delta) <= 180 else 90.0


def harapan_mutlak(delta: float) -> float:
    """Persamaan (1) naskah lama: arccos |cos| -> sudut terlipat di 90."""
    d = abs(delta) % 180.0
    return min(d, 180.0 - d)


def main() -> None:
    gagal = 0

    def periksa(nama: str, syarat: bool, rinci: str = "") -> None:
        nonlocal gagal
        gagal += not syarat
        print("  %-5s %s%s" % ("LULUS" if syarat else "GAGAL", nama,
                               ("  (" + rinci + ")") if rinci else ""))

    print("1. Penjepitan di 90 derajat, skalar lawan batch")
    print("   %7s %10s %10s %10s %12s" % ("delta", "skalar", "batch", "jepit",
                                         "|cos| (lama)"))
    deltas = (0.0, 45.0, 89.0, 90.0, 91.0, 120.0, 180.0)
    kumpulan = np.stack([tulang(d) for d in deltas])
    batch = cobb_angles_batch(kumpulan, TINGGI)
    for i, d in enumerate(deltas):
        sk = cobb_angles(tulang(d), TINGGI)
        bm = float(batch["main"][i]) if isinstance(batch, dict) else float(batch[i][0])
        print("   %7.1f %10.4f %10.4f %10.4f %12.4f"
              % (d, sk["main"], bm, harapan_jepit(d), harapan_mutlak(d)))
        periksa("delta %.0f: skalar = rumus jepit" % d,
                abs(sk["main"] - harapan_jepit(d)) < 1e-6)
        periksa("delta %.0f: batch = skalar" % d, abs(bm - sk["main"]) < 1e-9)
    periksa("delta 120: rumus jepit dan |cos| BERBEDA (90 lawan 60)",
            abs(cobb_angles(tulang(120.0), TINGGI)["main"] - 90.0) < 1e-6
            and abs(harapan_mutlak(120.0) - 60.0) < 1e-9)

    print("\n2. Vertebra degenerat (endplate panjang nol)")
    deg = cobb_angles(tulang(30.0, indeks=8, degenerat=3), TINGGI)
    print("   vertebra 3 berimpit, vertebra 8 diputar 30 -> sudut utama %.4f"
          % deg["main"])
    periksa("tidak ada NaN atau galat", np.isfinite(deg["main"]))
    periksa("vertebra degenerat diperlakukan sebagai SEJAJAR (kosinus NaN -> 1)",
            abs(deg["main"] - 30.0) < 1e-6,
            "kebijakan kode resmi: nan_to_num(nan=1.0); tidak diumumkan, tidak "
            "memicu galat")
    sendiri = cobb_angles(tulang(0.0, degenerat=3), TINGGI)
    periksa("tulang lurus + satu vertebra degenerat -> 0 derajat",
            abs(sendiri["main"]) < 1e-6)

    print("\n3. Presisi float32 lawan float64")
    for d in (45.0, 89.0, 91.0):
        p64 = tulang(d)
        a64 = cobb_angles(p64, TINGGI)["main"]
        a32 = cobb_angles(p64.astype(np.float32), TINGGI)["main"]
        periksa("delta %.0f: float32 dan float64 sama dalam 1e-4 derajat" % d,
                abs(a64 - a32) < 1e-4, "%.6f lawan %.6f" % (a32, a64))

    print("\n%s" % ("SEMUA LULUS" if not gagal else "%d UJI GAGAL" % gagal))
    sys.exit(1 if gagal else 0)


if __name__ == "__main__":
    main()
