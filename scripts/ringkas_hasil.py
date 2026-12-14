"""Rangkum berkas hasil JSON lima seed menjadi rerata plus-minus simpangan baku.

    python scripts/ringkas_hasil.py results/t4
    python scripts/ringkas_hasil.py results/t5t7 --pola "seed*.json"
    python scripts/ringkas_hasil.py results/t5t7 --kunci mae_gabungan smape

Berlaku untuk hasil T4 maupun T5-T7. Kunci dicari secara rekursif ke dalam
JSON; `conformal.tingkat_95.ternormalisasi.picp` misalnya menjadi tiga kunci
berindeks `[0]`, `[1]`, `[2]` untuk ketiga sudut.

Disiplin yang ditetapkan knowledge base Bagian 8: dataset ini terlalu kecil
untuk hasil satu jalan, jadi yang dilaporkan selalu rerata beserta simpangan
bakunya atas lima seed. Skrip ini MEMPERINGATKAN bila seednya kurang dari
lima, dan tidak menyembunyikannya di catatan kaki.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

# Kunci yang nilainya tidak boleh dirata-ratakan: ia penanda, bukan ukuran.
LEWATI = {"seed", "cuplikan", "k_dropout", "n_kalibrasi", "n_uji", "detik",
          "epoch_terbaik", "pemanasan", "p_per_titik", "p_per_citra",
          # Blok per citra dan kurva penuh: datanya untuk gambar, bukan untuk
          # dirata-ratakan menjadi ratusan kunci tak terbaca.
          "per_citra", "paling_tak_pasti", "empiris", "nominal", "parameter"}


def ratakan(d, awalan: str = "") -> dict[str, float]:
    """Pipihkan JSON bersarang menjadi {kunci.bertitik: angka}."""
    keluar = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in LEWATI:
                continue
            keluar.update(ratakan(v, "%s%s." % (awalan, k)))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            if isinstance(v, (int, float, bool, list, dict)):
                keluar.update(ratakan(v, "%s[%d]." % (awalan, i)))
    elif isinstance(d, bool):
        keluar[awalan.rstrip(".")] = float(d)
    elif isinstance(d, (int, float)) and np.isfinite(d):
        keluar[awalan.rstrip(".")] = float(d)
    return keluar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("direktori", type=Path)
    ap.add_argument("--pola", default="seed*.json")
    ap.add_argument("--kunci", nargs="*", default=None,
                    help="hanya kunci ini (cocok sebagian); bawaan semuanya")
    ap.add_argument("--naskah", action="store_true",
                    help="cetak juga bentuk siap salin ke LaTeX")
    a = ap.parse_args()

    berkas = sorted(p for p in a.direktori.glob(a.pola)
                    if "riwayat" not in p.name)
    if not berkas:
        raise SystemExit("tidak ada berkas %s di %s" % (a.pola, a.direktori))

    data, seeds = [], []
    for b in berkas:
        d = json.loads(b.read_text(encoding="utf-8"))
        seeds.append(d.get("seed"))
        data.append(ratakan(d))

    semua = sorted(set().union(*[set(d) for d in data]))
    if a.kunci:
        semua = [k for k in semua if any(s in k for s in a.kunci)]

    print("%s  |  pola %s  |  %d jalan, seed %s"
          % (a.direktori, a.pola, len(data), seeds))
    print()
    lebar = min(max(len(k) for k in semua), 56)
    print("%-*s %10s %10s %9s %9s %3s"
          % (lebar, "kunci", "rerata", "simpangan", "min", "maks", "n"))
    print("-" * (lebar + 46))
    baris_naskah = []
    for k in semua:
        nilai = [d[k] for d in data if k in d]
        if not nilai:
            continue
        v = np.asarray(nilai, np.float64)
        sd = v.std(ddof=1) if v.size > 1 else 0.0
        print("%-*s %10.4f %10.4f %9.4f %9.4f %3d"
              % (lebar, k[-lebar:], v.mean(), sd, v.min(), v.max(), v.size))
        baris_naskah.append("%s & %.2f $\\pm$ %.2f" % (k, v.mean(), sd))

    if a.naskah:
        print()
        print("Bentuk siap salin:")
        for b in baris_naskah:
            print("  " + b)

    if len(data) < 5:
        print()
        print("PERINGATAN: baru %d seed. Disiplin eksperimen menuntut minimal 5."
              % len(data))


if __name__ == "__main__":
    main()
