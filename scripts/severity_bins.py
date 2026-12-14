"""Distribusi keparahan 481 citra latih menurut kategori angular SOSORT.

Kategori diambil dari pedoman (SOSORT 2016, diadopsi PNPK Kemenkes 2021), bukan
dari pembagian buatan sendiri, supaya tabel di naskah sejalan dengan Tabel I.
Dasar penggolongan: sudut Cobb terbesar dari tiga sudut acuan tiap citra.

    python scripts/severity_bins.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANGLES = ROOT / "data" / "aasce" / "extracted" / "train_txt" / "angles.csv"

BINS = [
    ("Bukan skoliosis / not scoliosis", 0.0, 10.0),
    ("Low", 10.0, 20.0),
    ("Moderate", 20.0, 35.0),
    ("Moderate to severe", 35.0, 40.0),
    ("Severe", 40.0, 50.0),
    ("Severe to very severe", 50.0, 55.0),
    ("Very severe", 55.0, float("inf")),
]


def main() -> None:
    angles = np.loadtxt(ANGLES, delimiter=",")
    largest = angles.max(axis=1)
    n = len(largest)
    print(f"citra: {n}")
    print(f"sudut terbesar: min {largest.min():.2f}, median {np.median(largest):.2f}, "
          f"rerata {largest.mean():.2f}, maks {largest.max():.2f}")
    print(f"{'kategori':<34}{'n':>5}{'%':>7}  rerata sudut maks")
    for name, lo, hi in BINS:
        m = (largest >= lo) & (largest < hi)
        if m.sum():
            print(f"{name:<34}{m.sum():>5}{100*m.mean():>6.1f}%  {largest[m].mean():>10.2f}")
        else:
            print(f"{name:<34}{0:>5}{0.0:>6.1f}%  {'-':>10}")
    over90 = largest > 90
    print(f"\ncatatan: {over90.sum()} citra bersudut acuan > 90 derajat "
          f"({', '.join(f'{v:.2f}' for v in sorted(largest[over90], reverse=True))})")


if __name__ == "__main__":
    main()
