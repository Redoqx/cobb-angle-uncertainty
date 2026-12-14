"""Pemuat anotasi landmark: versi asli AASCE dan versi terkurasi Kordon.

Dua sumber anotasi dipakai proyek ini, dan **keduanya tidak memakai tata letak
maupun urutan yang sama**. Seluruh jebakannya terdokumentasi di
docs/landmark-format.md; berkas ini membungkusnya supaya pemanggil tidak perlu
mengingatnya lagi.

Yang paling berbahaya: anotasi terkurasi **tidak selalu memuat 17 vertebra**,
dan vertebra yang hilang tidak selalu di ujung. Memasangkan titik berdasarkan
urutan kemunculan akan menggeser label tanpa memunculkan galat apa pun -- pada
satu citra seluruh 16 label meleset satu posisi. Karena itu pemasangan di sini
selalu lewat atribut `id`.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.geometry.cobb import N_POINTS, N_VERTEBRA, denormalize

# Urutan baku vertebra: 12 torakal lalu 5 lumbal.
LABEL_VERTEBRA = (tuple("T%d" % i for i in range(1, 13))
                  + tuple("L%d" % i for i in range(1, 6)))
assert len(LABEL_VERTEBRA) == N_VERTEBRA

_POLA = re.compile(r'<annotation id="([^"]+)">\s*<pos>([^<]+)</pos>')


class AnotasiTakLengkap(ValueError):
    """Anotasi terkurasi memuat kurang dari 17 vertebra.

    Sesuai keputusan K1, citra semacam ini dikecualikan dari percobaan yang
    berlatih memakai anotasi terkurasi, bukan ditambal diam-diam.
    """

    def __init__(self, stem: str, ada: list[str]):
        self.stem = stem
        self.ada = ada
        hilang = [v for v in LABEL_VERTEBRA if v not in set(ada)]
        super().__init__("%s hanya punya %d vertebra; hilang: %s"
                         % (stem, len(ada), ", ".join(hilang)))


# --------------------------------------------------------------- versi asli
def muat_asli(baris136: np.ndarray, lebar: int, tinggi: int) -> np.ndarray:
    """Satu baris `landmarks.csv` -> (68,2) piksel, tata urutan AASCE.

    Tata urutan AASCE per vertebra: kiri-atas, kanan-atas, kiri-bawah,
    kanan-bawah.
    """
    return denormalize(baris136, lebar, tinggi)


# ----------------------------------------------------------- versi terkurasi
def baca_xml(path: Path) -> dict[str, np.ndarray]:
    """XML terkurasi -> {id vertebra: (4,2)} dalam urutan titik ASLI berkas.

    Urutan titik pada XML Kordon adalah kiri-atas, kanan-atas, kanan-bawah,
    kiri-bawah -- berbeda dari AASCE pada dua titik terakhir.
    """
    teks = Path(path).read_text(errors="replace")
    hasil = {}
    for vid, pos in _POLA.findall(teks):
        nilai = np.array([float(x) for x in pos.split()], dtype=np.float64)
        if nilai.size != 8:
            raise ValueError("%s: vertebra %s punya %d nilai, seharusnya 8"
                             % (path, vid, nilai.size))
        hasil[vid] = nilai.reshape(4, 2)
    return hasil


def muat_terkurasi(path: Path) -> np.ndarray:
    """XML terkurasi -> (68,2) piksel dalam tata urutan AASCE.

    Dua penyesuaian dilakukan di sini:

    1. **Pemasangan lewat `id`.** Vertebra disusun menurut LABEL_VERTEBRA, bukan
       menurut urutan kemunculan di berkas.
    2. **Penukaran titik ke-3 dan ke-4.** XML memakai urutan
       (kiri-atas, kanan-atas, kanan-bawah, kiri-bawah); tata AASCE memakai
       (kiri-atas, kanan-atas, kiri-bawah, kanan-bawah). Tanpa penukaran ini,
       rumus titik tengah pada `cobb_angles` menghitung tengah kedua diagonal,
       yang keduanya adalah pusat vertebra, sehingga vektornya mendekati nol.

    Melempar `AnotasiTakLengkap` bila ada vertebra yang tidak hadir.
    """
    path = Path(path)
    per_id = baca_xml(path)
    kurang = [v for v in LABEL_VERTEBRA if v not in per_id]
    if kurang:
        raise AnotasiTakLengkap(path.stem, sorted(per_id, key=_urutan))

    quad = np.stack([per_id[v] for v in LABEL_VERTEBRA], axis=0)   # (17,4,2)
    quad = quad[:, [0, 1, 3, 2], :]                                # -> tata AASCE
    pts = quad.reshape(N_POINTS, 2)
    if pts.shape != (N_POINTS, 2):
        raise AssertionError(pts.shape)
    return pts


def _urutan(vid: str) -> int:
    try:
        return LABEL_VERTEBRA.index(vid)
    except ValueError:
        return len(LABEL_VERTEBRA)


def daftar_tak_lengkap(dir_xml: Path) -> dict[str, list[str]]:
    """{stem berkas: daftar vertebra yang ada} untuk XML berjumlah bukan 17."""
    hasil = {}
    for p in sorted(Path(dir_xml).glob("*.xml")):
        ada = list(baca_xml(p))
        if len(ada) != N_VERTEBRA:
            hasil[p.stem] = sorted(ada, key=_urutan)
    return hasil
