"""Rangkum hasil lima seed T3 menjadi rerata plus-minus simpangan baku.

    python scripts/ringkas_t3.py

Dataset ini kecil, sehingga hasil satu jalan tidak bermakna. Disiplin yang
ditetapkan knowledge base Bagian 8: minimal lima seed, dilaporkan sebagai
rerata beserta simpangan bakunya, bukan angka tunggal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

HASIL = AKAR / "results" / "t3"
BARIS = [("galat_landmark_px", "Galat landmark (px asli)"),
         ("mae_utama", "MAE sudut utama (deg)"),
         ("mae_atas", "MAE sudut atas (deg)"),
         ("mae_bawah", "MAE sudut bawah (deg)"),
         ("mae_gabungan", "MAE gabungan (deg)"),
         ("smape", "SMAPE (%)"),
         ("epoch_terbaik", "Epoch terbaik"),
         ("detik", "Durasi (detik)")]


def main() -> None:
    berkas = sorted(HASIL.glob("seed*.json"))
    if not berkas:
        raise SystemExit("belum ada hasil di %s" % HASIL)
    data = []
    for b in berkas:
        d = json.loads(b.read_text(encoding="utf-8"))
        data.append(d)
    data.sort(key=lambda d: d["seed"])
    seeds = [d["seed"] for d in data]

    print("Hasil T3 — model dasar titik tunggal")
    print("seed: %s  (%d jalan)" % (", ".join(map(str, seeds)), len(seeds)))
    par = data[0].get("parameter", {})
    if par:
        print("parameter model: %s" % format(par["total"], ","))
    print()
    lebar = max(len(n) for _, n in BARIS)
    print("%-*s %12s %12s %10s %10s" % (lebar, "metrik", "rerata", "simpangan",
                                        "min", "maks"))
    print("-" * (lebar + 48))
    for kunci, nama in BARIS:
        nilai = [d[kunci] for d in data if kunci in d]
        if not nilai:
            continue
        a = np.asarray(nilai, dtype=np.float64)
        sd = a.std(ddof=1) if a.size > 1 else 0.0
        print("%-*s %12.4f %12.4f %10.4f %10.4f"
              % (lebar, nama, a.mean(), sd, a.min(), a.max()))

    print()
    print("Untuk disalin ke naskah:")
    for kunci, nama in BARIS[:6]:
        nilai = [d[kunci] for d in data if kunci in d]
        if not nilai:
            continue
        a = np.asarray(nilai, dtype=np.float64)
        sd = a.std(ddof=1) if a.size > 1 else 0.0
        print("  %-28s %.2f $\\pm$ %.2f" % (nama, a.mean(), sd))

    gagal = [g for d in data for g in d.get("gagal", [])]
    if gagal:
        print()
        print("citra yang sudutnya gagal dihitung: %d kejadian" % len(gagal))
        for g in gagal[:5]:
            print("   ", g)

    if len(data) < 5:
        print()
        print("PERINGATAN: baru %d seed. Disiplin eksperimen menuntut minimal 5."
              % len(data))


if __name__ == "__main__":
    main()
