"""Uji pemuat data T2.

    python scripts/check_data.py

Syarat selesai T2 (docs/status-dan-rencana.md): uji membuktikan sudut hasil
loader sama dengan sudut dari koordinat asli, dan tiga citra anomali tertangani
sesuai keputusan K1.

Catatan penting soal sudut dan kanvas: letterbox memakai skala isotropik,
sehingga sudut UTAMA kekal. Namun kriteria pemilihan cabang pada definisi resmi
berupa (y_atas + y_bawah) / tinggi_citra, dan padding menggeser y tanpa
menggeser tinggi kanvas. Maka sudut kedua dan ketiga TIDAK dijamin kekal di
ruang kanvas. Itulah sebabnya pipeline memetakan prediksi kembali ke piksel asli
sebelum menghitung sudut, dan uji di bawah memeriksa kesetiaan pemetaan balik
itu, bukan sekadar sudut di kanvas.
"""
from __future__ import annotations

import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy dan torch

import numpy as np  # noqa: E402

from src.data import transforms as T                      # noqa: E402
from src.data.annotations import (AnotasiTakLengkap,       # noqa: E402
                                  daftar_tak_lengkap, muat_terkurasi)
from src.data.dataset import DIR_CITRA, DIR_XML, DatasetCobb  # noqa: E402
import cv2  # noqa: E402
from src.geometry.cobb import cobb_angles                  # noqa: E402

lolos = 0
gagal = 0


def uji(nama: str, kondisi: bool, keterangan: str = "") -> None:
    global lolos, gagal
    if kondisi:
        lolos += 1
        print("  OK    %s" % nama)
    else:
        gagal += 1
        print("  GAGAL %s %s" % (nama, keterangan))


print("=" * 72)
print("1. Matriks affine")
print("=" * 72)

m = T.matriks_letterbox(755, 2125)
pts = np.array([[100.0, 200.0], [700.0, 2000.0], [0.0, 0.0]])
bolak = T.terapkan_titik(T.balik(m), T.terapkan_titik(m, pts))
uji("pemetaan balik memulihkan titik asli", np.allclose(bolak, pts, atol=1e-9),
    "selisih maks %.2e" % np.abs(bolak - pts).max())

# skala isotropik: jarak apa pun diskalakan dengan faktor yang sama
d_asli = np.linalg.norm(pts[1] - pts[0])
d_kanvas = np.linalg.norm(T.terapkan_titik(m, pts)[1] - T.terapkan_titik(m, pts)[0])
s = min(384 / 755, 1024 / 2125)
uji("skala isotropik pada kedua sumbu",
    abs(d_kanvas / d_asli - s) < 1e-9, "rasio %.9f vs %.9f" % (d_kanvas / d_asli, s))

uji("citra termuat utuh di kanvas",
    T.terapkan_titik(m, np.array([[755.0, 2125.0]]))[0].max() <= 1024 + 1e-9)

print()
print("=" * 72)
print("2. Kekekalan sudut Cobb terhadap transformasi")
print("=" * 72)

# tulang belakang buatan: tiap vertebra miring bertambah 3 derajat
v = []
for i in range(17):
    t = np.deg2rad(3.0 * i)
    c, sn = np.cos(t), np.sin(t)
    for dx, dy in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
        v.append([300 + c * dx - sn * dy, 150.0 + 100.0 * i + sn * dx + c * dy])
v = np.array(v)
dasar = cobb_angles(v, 1800.0)["main"]

rot = T.matriks_rotasi(17.0, lebar=600, tinggi=1800)
uji("rotasi menyeluruh tidak mengubah sudut utama",
    abs(cobb_angles(T.terapkan_titik(rot, v), 1800.0)["main"] - dasar) < 1e-6,
    "%.6f vs %.6f" % (cobb_angles(T.terapkan_titik(rot, v), 1800.0)["main"], dasar))

cer = T.matriks_cermin(lebar=600)
v_cer = T.tukar_kiri_kanan(T.terapkan_titik(cer, v))
uji("cermin + penukaran titik sudut tidak mengubah sudut utama",
    abs(cobb_angles(v_cer, 1800.0)["main"] - dasar) < 1e-6,
    "%.6f vs %.6f" % (cobb_angles(v_cer, 1800.0)["main"], dasar))

# Penukaran titik sudut TIDAK dibutuhkan demi sudutnya. Mencerminkan tanpa
# menukar pun menghasilkan sudut yang sama, sebab vektor sumbu tiap vertebra
# hanya berbalik komponen x-nya dan hasil kali titik membatalkan tandanya:
# (-dx_i)(-dx_j) = dx_i dx_j. Yang rusak adalah MAKNA LABEL.
v_salah = T.terapkan_titik(cer, v)          # dicerminkan TANPA menukar label
uji("cermin tanpa penukaran tetap memberi sudut sama (sifat, bukan izin)",
    abs(cobb_angles(v_salah, 1800.0)["main"] - dasar) < 1e-6)


def _titik0_paling_kiri(pts: np.ndarray) -> bool:
    """Apakah titik 'kiri' tiap vertebra memang di kiri pasangannya?

    Pemeriksaannya BERPASANGAN (indeks 0 lawan 1, dan 2 lawan 3), bukan
    terhadap keempat titik sekaligus. Pada vertebra yang miring tajam, sudut
    kiri-atas bisa saja bukan titik paling kiri secara mutlak, padahal ia tetap
    berada di kiri sudut kanan-atas. Selisih x antar pasangan itu sebanding
    dengan kosinus kemiringan, sehingga tandanya tetap sampai 90 derajat.
    """
    q = np.asarray(pts).reshape(-1, 4, 2)
    return bool(np.all(q[:, 0, 0] < q[:, 1, 0]) and np.all(q[:, 2, 0] < q[:, 3, 0]))


uji("sebelum cermin, indeks 0 ada di kiri indeks 1", _titik0_paling_kiri(v))
uji("cermin TANPA penukaran merusak makna label indeks 0",
    not _titik0_paling_kiri(v_salah),
    "indeks 0 masih di kiri, padahal citra sudah dicerminkan")
uji("cermin DENGAN penukaran memulihkan makna label indeks 0",
    _titik0_paling_kiri(v_cer))

print()
print("=" * 72)
print("3. Anotasi terkurasi dipasangkan lewat id, bukan urutan")
print("=" * 72)

tak_lengkap = daftar_tak_lengkap(DIR_XML)
uji("tepat tiga citra beranotasi tidak lengkap", len(tak_lengkap) == 3,
    "ditemukan %d" % len(tak_lengkap))
for stem, ada in sorted(tak_lengkap.items()):
    print("        %-40s %d vertebra" % (stem, len(ada)))

# 275 E: seluruh label bergeser satu posisi, jadi pemasangan berbasis urutan
# akan salah total. Pemasangan lewat id harus menolaknya sebagai tak lengkap.
try:
    muat_terkurasi(DIR_XML / "sunhl-1th-20-Jan-2017-275 E AP.xml")
    uji("275 E ditolak sebagai tak lengkap", False, "justru termuat")
except AnotasiTakLengkap as e:
    uji("275 E ditolak sebagai tak lengkap", "T1" in str(e),
        "pesan: %s" % e)

print()
print("=" * 72)
print("4. Pemuat: sudut dari loader == sudut acuan dataset")
print("=" * 72)

ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
uji("set uji berisi 50 citra", len(ds) == 50, "dapat %d" % len(ds))

selisih = []
bolak_maks = 0.0
for i in range(len(ds)):
    b = ds[i]
    # (a) sudut dari koordinat asli harus cocok dengan angles.csv
    h = cobb_angles(b["titik_asli"], float(b["titik_asli"][:, 1].max()))
    # tinggi citra sebenarnya dibutuhkan untuk kriteria cabang
    tinggi = cv2.imread(str(DIR_CITRA / b["nama"]), cv2.IMREAD_GRAYSCALE).shape[0]
    h = cobb_angles(b["titik_asli"], float(tinggi))
    hitung = np.array([h["main"], h["upper"], h["lower"]])
    selisih.append(np.abs(hitung - b["sudut_acuan"]).max())
    # (b) kanvas -> asli harus memulihkan titik asli
    pulih = T.terapkan_titik(b["affine_balik"], b["titik"])
    bolak_maks = max(bolak_maks, float(np.abs(pulih - b["titik_asli"]).max()))

selisih = np.array(selisih)
uji("pemetaan kanvas->asli memulihkan landmark (< 1e-9 px)", bolak_maks < 1e-9,
    "selisih maks %.2e px" % bolak_maks)
print("        selisih sudut terhadap angles.csv: median %.4f  rerata %.4f  maks %.4f deg"
      % (np.median(selisih), selisih.mean(), selisih.max()))
uji("median selisih sudut < 0,01 deg", float(np.median(selisih)) < 0.01)

print()
print("=" * 72)
print("5. Augmentasi tidak merusak sudut")
print("=" * 72)

ds_aug = DatasetCobb("latih", anotasi="asli", augmentasi=True, seed=0)
beda = []
dicerminkan = 0
for i in range(40):
    b = ds_aug[i]
    tinggi = cv2.imread(str(DIR_CITRA / b["nama"]), cv2.IMREAD_GRAYSCALE).shape[0]
    asli = cobb_angles(b["titik_asli"], float(tinggi))["main"]
    # sudut utama kekal terhadap similaritas, jadi dapat diperiksa di kanvas
    aug = cobb_angles(b["titik"], 1024.0)["main"]
    beda.append(abs(aug - asli))
    dicerminkan += int(b["dicerminkan"])
beda = np.array(beda)
print("        dari 40 butir, %d dicerminkan" % dicerminkan)
print("        selisih sudut utama kanvas vs asli: maks %.6f deg" % beda.max())
uji("sudut utama kekal di bawah rotasi, cermin, dan letterbox", beda.max() < 1e-6,
    "maks %.6f" % beda.max())

print()
print("=" * 72)
print("6. Keputusan K1: anotasi terkurasi melewati citra tak lengkap")
print("=" * 72)

ds_kur = DatasetCobb("latih", anotasi="terkurasi", augmentasi=False)
print("        dilewati: %s" % (", ".join(ds_kur.dilewati) or "tidak ada"))
uji("tiga citra tak lengkap seluruhnya ada di bagian latih",
    len(ds_kur.dilewati) == 3, "dilewati %d" % len(ds_kur.dilewati))
uji("set latih terkurasi berisi 331 - 3 = 328 citra", len(ds_kur) == 328,
    "dapat %d" % len(ds_kur))

ds_kur_uji = DatasetCobb("uji", anotasi="terkurasi", augmentasi=False)
uji("set uji identik untuk kedua jenis anotasi (50 citra, nol dilewati)",
    len(ds_kur_uji) == 50 and not ds_kur_uji.dilewati,
    "%d citra, %d dilewati" % (len(ds_kur_uji), len(ds_kur_uji.dilewati)))

print()
print("=" * 72)
print("lolos %d, gagal %d" % (lolos, gagal))
print("=" * 72)
sys.exit(1 if gagal else 0)
