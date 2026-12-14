"""Praproses geometris dan fotometrik untuk citra beserta landmark-nya.

Gagasan pokok berkas ini: **satu matriks affine untuk citra dan titik**.

Cara yang lumrah -- `cv2.resize` untuk citra lalu mengalikan koordinat dengan
faktor skala -- menyimpan dua representasi transformasi yang sama dan membuka
peluang keduanya berbeda tipis. `cv2.resize` ke ukuran bulat $(n_w, n_h)$
sebenarnya menerapkan skala $n_w/w$ pada sumbu x dan $n_h/h$ pada sumbu y, dan
keduanya tidak persis sama setelah pembulatan. Skala yang berbeda antar sumbu
**mengubah sudut** -- persis cacat yang diperingatkan knowledge base Bagian 5.

Karena itu di sini dipakai `cv2.warpAffine` dengan matriks yang sama persis
untuk memetakan citra dan titik. Skalanya dijamin isotropik, sehingga sudut
Cobb kekal, dan pemetaan baliknya cukup membalik satu matriks.

Rujukan keputusan: docs/status-dan-rencana.md Bagian 4.2
  kanvas 1024 x 384 letterbox, CLAHE clip 2,0 petak 8 x 8,
  augmentasi ringan: cermin mendatar + rotasi +-10 deg + kecerahan/kontras +-10%
"""
from __future__ import annotations

import cv2
import numpy as np

# OpenCV menyalakan kolam OpenMP-nya sendiri saat pertama kali bekerja. Kalau
# torch sudah lebih dulu memuat runtime OpenMP-nya, Windows memunculkan
# "OMP: Error #15: libiomp5md.dll already initialized" dan proses berhenti.
#
# Jalan keluarnya bukan KMP_DUPLICATE_LIB_OK, yang oleh Intel sendiri disebut
# tidak aman dan dapat menghasilkan angka salah secara diam-diam, melainkan
# mematikan threading OpenCV. Di pipeline PyTorch hal ini memang dianjurkan:
# paralelismenya ditangani worker DataLoader, sehingga thread OpenCV justru
# menimbulkan oversubscription. Ini juga membuat pengukuran latensi CPU pada
# satu dan empat utas (keputusan K9) menjadi bermakna.
cv2.setNumThreads(0)

# Kanvas masukan (tinggi, lebar). Rasio 2,67 adalah kelipatan 32 terdekat
# dengan median rasio data acuan 2,69, sehingga padding membuang paling sedikit.
TINGGI_KANVAS = 1024
LEBAR_KANVAS = 384

CLAHE_CLIP = 2.0
CLAHE_PETAK = (8, 8)


# ------------------------------------------------------------------- affine
def _homogen(m23: np.ndarray) -> np.ndarray:
    """(2,3) -> (3,3) supaya dapat dikomposisikan dengan perkalian matriks."""
    m = np.eye(3, dtype=np.float64)
    m[:2] = m23
    return m


def matriks_letterbox(w: int, h: int,
                      lebar: int = LEBAR_KANVAS,
                      tinggi: int = TINGGI_KANVAS) -> np.ndarray:
    """Matriks (2,3) yang memuat citra w x h ke kanvas tanpa mengubah rasio.

    Skala dipilih satu nilai untuk kedua sumbu, lalu sisa ruangnya dibagi rata
    kiri-kanan dan atas-bawah. Karena skalanya isotropik, sudut antar vektor
    mana pun kekal.
    """
    s = min(lebar / w, tinggi / h)
    px = (lebar - w * s) / 2.0
    py = (tinggi - h * s) / 2.0
    return np.array([[s, 0.0, px],
                     [0.0, s, py]], dtype=np.float64)


def matriks_rotasi(sudut_deg: float,
                   lebar: int = LEBAR_KANVAS,
                   tinggi: int = TINGGI_KANVAS) -> np.ndarray:
    """Rotasi terhadap pusat kanvas.

    Rotasi menyeluruh TIDAK mengubah sudut Cobb, sebab sudut Cobb diukur antar
    vertebra, bukan terhadap sumbu citra. Sifat itu diuji di uji diri.
    """
    cx, cy = lebar / 2.0, tinggi / 2.0
    t = np.deg2rad(sudut_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, cx - c * cx + s * cy],
                     [s, c, cy - s * cx - c * cy]], dtype=np.float64)


def matriks_cermin(lebar: int = LEBAR_KANVAS) -> np.ndarray:
    """Pencerminan mendatar pada kanvas."""
    return np.array([[-1.0, 0.0, lebar - 1.0],
                     [0.0, 1.0, 0.0]], dtype=np.float64)


def gabung(*matriks: np.ndarray) -> np.ndarray:
    """Komposisi affine; yang pertama diterapkan paling akhir.

    gabung(A, B) berarti terapkan B dulu baru A, sesuai urutan baca rumus
    matematika A(B(x)).
    """
    hasil = np.eye(3, dtype=np.float64)
    for m in matriks:
        hasil = hasil @ _homogen(m)
    return hasil[:2]


def terapkan_titik(m23: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Petakan array (N,2) dengan matriks affine (2,3)."""
    pts = np.asarray(pts, np.float64)
    return pts @ m23[:, :2].T + m23[:, 2]


def balik(m23: np.ndarray) -> np.ndarray:
    """Matriks kebalikan, untuk memetakan prediksi kembali ke piksel asli.

    Sudut WAJIB dihitung pada koordinat piksel asli, bukan pada kanvas, supaya
    sebanding dengan sudut acuan dataset.
    """
    return np.linalg.inv(_homogen(m23))[:2]


# ------------------------------------------------------------------- citra
def clahe(img: np.ndarray,
          clip: float = CLAHE_CLIP,
          petak: tuple[int, int] = CLAHE_PETAK) -> np.ndarray:
    """Penguatan kontras adaptif terbatas histogram, pada citra keabuan 8-bit."""
    if img.dtype != np.uint8:
        raise ValueError("CLAHE menuntut citra 8-bit, dapat %s" % img.dtype)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=petak).apply(img)


def warp(img: np.ndarray, m23: np.ndarray,
         lebar: int = LEBAR_KANVAS,
         tinggi: int = TINGGI_KANVAS) -> np.ndarray:
    """Terapkan matriks yang sama persis dengan yang dipakai untuk titik."""
    return cv2.warpAffine(img, m23.astype(np.float32), (lebar, tinggi),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def jitter_fotometrik(img: np.ndarray, kecerahan: float, kontras: float
                      ) -> np.ndarray:
    """Goyangan kecerahan dan kontras. Tidak menyentuh geometri sama sekali.

    `kecerahan` dan `kontras` adalah pecahan, misalnya 0,1 berarti +10%.
    """
    out = img.astype(np.float32) * (1.0 + kontras) + 255.0 * kecerahan
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------- penukaran titik sudut
def tukar_kiri_kanan(pts: np.ndarray) -> np.ndarray:
    """Tukar titik sudut kiri dan kanan tiap vertebra setelah pencerminan.

    Urutan AASCE per vertebra adalah (kiri-atas, kanan-atas, kiri-bawah,
    kanan-bawah). Setelah citra dicerminkan, titik yang tadinya di kiri kini
    berada di kanan, sehingga labelnya harus ikut ditukar: indeks 0<->1 dan
    2<->3.

    Tanpa penukaran ini, vektor sumbu mendatar tiap vertebra berbalik arah dan
    sudut Cobb yang dihitung menjadi salah -- tanpa memunculkan galat apa pun.
    """
    p = np.asarray(pts, np.float64).reshape(-1, 4, 2)
    return p[:, [1, 0, 3, 2], :].reshape(-1, 2)
