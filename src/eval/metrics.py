"""Metrik evaluasi: SMAPE resmi challenge, MAE per sudut, dan galat landmark.

SMAPE di sini mengikuti definisi resmi AASCE: selisih dijumlahkan atas KETIGA
sudut lebih dulu, baru dirata-ratakan antar citra. Menghitung SMAPE per sudut
lalu merata-ratakannya memberi angka yang berbeda dan tidak sebanding dengan
angka terbitan.
"""
from __future__ import annotations

import numpy as np

from src.data import transforms as T
from src.geometry.cobb import cobb_angles


def smape(prediksi: np.ndarray, acuan: np.ndarray) -> float:
    """SMAPE resmi, dalam persen. Masukan (N,3)."""
    prediksi = np.asarray(prediksi, np.float64)
    acuan = np.asarray(acuan, np.float64)
    pembilang = np.abs(prediksi - acuan).sum(axis=1)
    penyebut = (np.abs(prediksi) + np.abs(acuan)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(penyebut > 0, pembilang / penyebut, 0.0)
    return float(v.mean() * 100.0)


def mae_sudut(prediksi: np.ndarray, acuan: np.ndarray) -> dict[str, float]:
    """MAE tiap sudut dan gabungannya, dalam derajat."""
    e = np.abs(np.asarray(prediksi, np.float64) - np.asarray(acuan, np.float64))
    return {"mae_utama": float(e[:, 0].mean()),
            "mae_atas": float(e[:, 1].mean()),
            "mae_bawah": float(e[:, 2].mean()),
            "mae_gabungan": float(e.mean())}


def galat_landmark(titik_pred: np.ndarray, titik_acuan: np.ndarray) -> float:
    """Rerata jarak Euclidean antar landmark, dalam piksel ASLI.

    Dihitung di ruang piksel asli, bukan kanvas, supaya sebanding antar citra
    yang ukurannya berbeda-beda.
    """
    d = np.linalg.norm(np.asarray(titik_pred, np.float64)
                       - np.asarray(titik_acuan, np.float64), axis=-1)
    return float(d.mean())


def sudut_dari_kanvas(titik_kanvas: np.ndarray, affine_balik: np.ndarray,
                      tinggi_asli: float) -> np.ndarray:
    """Titik pada kanvas -> tiga sudut Cobb, lewat piksel asli.

    Pemetaan balik WAJIB dilakukan sebelum menghitung sudut. Kriteria pemilihan
    cabang pada definisi resmi berupa (y_atas + y_bawah) / tinggi_citra, dan
    letterbox menggeser y tanpa menggeser tinggi kanvas; menghitung sudut di
    ruang kanvas dapat memilih cabang yang berbeda.
    """
    asli = T.terapkan_titik(affine_balik, titik_kanvas)
    r = cobb_angles(asli, float(tinggi_asli))
    return np.array([r["main"], r["upper"], r["lower"]], dtype=np.float64)


def ringkas_seed(nilai: list[float]) -> str:
    """'rerata ± simpangan baku' untuk pelaporan multi-seed."""
    a = np.asarray(nilai, np.float64)
    return "%.3f ± %.3f" % (a.mean(), a.std(ddof=1) if a.size > 1 else 0.0)
