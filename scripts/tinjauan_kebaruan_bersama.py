"""Pemuat bersama untuk skrip di scripts/tinjauan-kebaruan/.

Diletakkan di scripts/ (bukan di dalam folder bertanda hubung) karena nama
folder `tinjauan-kebaruan` tidak dapat diimpor sebagai paket Python.
"""
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import src.runtime  # noqa: F401,E402

import numpy as np  # noqa: E402

from src.data.dataset import DatasetCobb  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402

DEG = 180.0 / np.pi


def ukur(pts, tinggi):
    """pts (B,68,2) -> (sudut utama kode resmi, sudut utama tak terlipat)."""
    kode = cobb_angles_batch(pts, tinggi)["main"]
    q = pts.reshape(-1, 17, 4, 2)
    v = (q[:, :, 1] + q[:, :, 3]) / 2 - (q[:, :, 0] + q[:, :, 2]) / 2
    a = np.arctan2(v[:, :, 1], v[:, :, 0]) * DEG
    return kode, np.abs(a[:, :, None] - a[:, None, :]).max(axis=(1, 2))


def muat(bagian="uji"):
    """(titik, panjang endplate median, tinggi citra, sudut acuan) per citra."""
    ds = DatasetCobb(bagian, anotasi="asli", augmentasi=False)
    titik, L, H, acuan = [], [], [], []
    for t in range(len(ds)):
        p = np.asarray(ds[t]["titik_asli"], np.float64)
        q = p.reshape(17, 4, 2)
        v = (q[:, 1] + q[:, 3]) / 2 - (q[:, 0] + q[:, 2]) / 2
        titik.append(p)
        L.append(np.median(np.linalg.norm(v, axis=1)))
        H.append(p[:, 1].max())
        acuan.append(ukur(p[None], np.array([H[-1]]))[0][0])
    return titik, np.asarray(L), np.asarray(H), np.asarray(acuan)
