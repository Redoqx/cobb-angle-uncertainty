"""Dataset PyTorch untuk AASCE: citra 1024 x 384 beserta 68 landmark-nya.

Pembagian data dibaca dari `configs/split.yaml` yang sudah dibekukan pada T1.
Dataset ini tidak pernah menarik pembagian sendiri.

Tidak memakai Albumentations. Augmentasi geometris dirangkai menjadi satu
matriks affine (lihat `transforms.py`), augmentasi fotometrik memakai OpenCV.

Keluaran tiap butir:

    citra        float32 (1, 1024, 384), rentang [0,1]
    titik        float64 (68, 2) koordinat pada KANVAS
    titik_asli   float64 (68, 2) koordinat pada PIKSEL ASLI
    affine       float64 (2, 3) pemetaan asli -> kanvas
    affine_balik float64 (2, 3) pemetaan kanvas -> asli
    sudut_acuan  float64 (3,)
    nama         str

Sudut WAJIB dihitung pada koordinat piksel asli. Pemanggil memetakan prediksi
kanvas kembali memakai `affine_balik` sebelum memanggil `cobb_angles`.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from torch.utils.data import Dataset

from src.data import transforms as T
from src.data.annotations import AnotasiTakLengkap, muat_asli, muat_terkurasi
from src.geometry.cobb import N_POINTS

AKAR = Path(__file__).resolve().parents[2]
DIR_CITRA = AKAR / "data" / "aasce" / "extracted" / "train"
DIR_TXT = AKAR / "data" / "aasce" / "extracted" / "train_txt"
DIR_XML = AKAR / "data" / "zenodo-curated" / "ann_train"
SPLIT = AKAR / "configs" / "split.yaml"

# Batas augmentasi, sesuai docs/status-dan-rencana.md Bagian 4.2. Sengaja
# ringan: 331 citra latih tidak memaafkan distorsi agresif.
ROTASI_MAKS = 10.0      # derajat
JITTER_MAKS = 0.10      # pecahan, untuk kecerahan dan kontras


def muat_split(bagian: str, path: Path = SPLIT) -> list[str]:
    """Daftar nama berkas untuk 'latih', 'kalibrasi', atau 'uji'."""
    if not path.exists():
        raise SystemExit("belum ada %s; jalankan python scripts/make_split.py"
                         % path)
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if bagian not in ("latih", "kalibrasi", "uji"):
        raise ValueError("bagian tidak dikenal: %s" % bagian)
    return list(d[bagian])


class DatasetCobb(Dataset):
    """Citra AASCE beserta landmark, siap untuk pelatihan maupun evaluasi.

    Parameter
    ---------
    bagian : 'latih' | 'kalibrasi' | 'uji'
    anotasi : 'asli' | 'terkurasi'
        Keputusan K3 menetapkan anotasi asli sebagai acuan pengujian; versi
        terkurasi dipakai untuk perbandingan kualitas label.
    augmentasi : bool
        Hanya dinyalakan pada bagian latih.
    seed : int | None
        Menentukan aliran acak augmentasi sehingga satu run dapat diulang.
    split : Path | None
        Berkas pembagian alternatif. Bawaannya `configs/split.yaml`, yaitu
        pembagian beku yang dipakai seluruh hasil utama. Parameter ini ada
        HANYA untuk uji daya tahan split berulang (temuan A3): hasil utama
        tidak boleh dilaporkan dari pembagian lain tanpa menyebutkannya.
    """

    def __init__(self, bagian: str = "latih", anotasi: str = "asli",
                 augmentasi: bool = False, seed: int | None = None,
                 split: Path | None = None):
        if anotasi not in ("asli", "terkurasi"):
            raise ValueError("anotasi tidak dikenal: %s" % anotasi)
        self.bagian = bagian
        self.anotasi = anotasi
        self.split = Path(split) if split else SPLIT
        self.augmentasi = augmentasi
        self._rng = np.random.default_rng(seed)

        semua = [l.strip() for l in
                 (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
        self._indeks = {n: i for i, n in enumerate(semua)}
        self._landmark = np.loadtxt(DIR_TXT / "landmarks.csv", delimiter=",")
        self._sudut = np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")

        nama = muat_split(bagian, self.split)

        # Keputusan K1: citra yang anotasi terkurasinya tidak lengkap
        # dikecualikan dari percobaan beranotasi terkurasi, bukan ditambal.
        self.dilewati: list[str] = []
        if anotasi == "terkurasi":
            simpan = []
            for n in nama:
                try:
                    muat_terkurasi(DIR_XML / (Path(n).stem + ".xml"))
                    simpan.append(n)
                except (AnotasiTakLengkap, FileNotFoundError):
                    self.dilewati.append(n)
            nama = simpan
        self.nama = nama

    def __len__(self) -> int:
        return len(self.nama)

    # ------------------------------------------------------------- bantu
    def _titik_asli(self, nama: str, lebar: int, tinggi: int) -> np.ndarray:
        if self.anotasi == "asli":
            i = self._indeks[nama]
            return muat_asli(self._landmark[i], lebar, tinggi)
        return muat_terkurasi(DIR_XML / (Path(nama).stem + ".xml"))

    def _affine(self, lebar: int, tinggi: int) -> tuple[np.ndarray, bool]:
        """Rangkai letterbox, lalu rotasi dan cermin bila augmentasi menyala."""
        m = T.matriks_letterbox(lebar, tinggi)
        cermin = False
        if self.augmentasi:
            sudut = float(self._rng.uniform(-ROTASI_MAKS, ROTASI_MAKS))
            m = T.gabung(T.matriks_rotasi(sudut), m)
            cermin = bool(self._rng.random() < 0.5)
            if cermin:
                m = T.gabung(T.matriks_cermin(), m)
        return m, cermin

    # ------------------------------------------------------------- butir
    def __getitem__(self, i: int) -> dict:
        nama = self.nama[i]
        img = cv2.imread(str(DIR_CITRA / nama), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(DIR_CITRA / nama)
        tinggi, lebar = img.shape

        titik_asli = self._titik_asli(nama, lebar, tinggi)
        img = T.clahe(img)

        m, cermin = self._affine(lebar, tinggi)
        kanvas = T.warp(img, m)
        titik = T.terapkan_titik(m, titik_asli)

        # Setelah pencerminan, titik yang tadinya di kiri kini di kanan.
        # Labelnya harus ikut ditukar, kalau tidak vektor sumbu tiap vertebra
        # berbalik arah dan sudutnya salah tanpa memunculkan galat.
        if cermin:
            titik = T.tukar_kiri_kanan(titik)

        if self.augmentasi:
            kanvas = T.jitter_fotometrik(
                kanvas,
                float(self._rng.uniform(-JITTER_MAKS, JITTER_MAKS)),
                float(self._rng.uniform(-JITTER_MAKS, JITTER_MAKS)))

        if titik.shape != (N_POINTS, 2):
            raise AssertionError(titik.shape)

        return {
            "citra": (kanvas.astype(np.float32) / 255.0)[None, ...],
            "titik": titik,
            "titik_asli": titik_asli,
            "affine": m,
            "affine_balik": T.balik(m),
            "sudut_acuan": self._sudut[self._indeks[nama]],
            "nama": nama,
            "dicerminkan": cermin,
        }
