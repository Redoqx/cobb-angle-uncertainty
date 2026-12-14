"""Penyetelan lingkungan yang WAJIB dijalankan sebelum NumPy dan torch dimuat.

    import src.runtime   # noqa: F401   <- impor proyek yang pertama

Masalahnya: lingkungan ini memuat dua salinan runtime OpenMP Intel,

    Lib/site-packages/torch/lib/libiomp5md.dll     milik torch
    Library/bin/libiomp5md.dll                     milik conda, dipakai MKL

dan keduanya berebut. Begitu torch dimuat lalu NumPy menjalankan operasi BLAS
pertamanya -- cukup satu perkalian matriks -- MKL menyalakan runtime OpenMP
kedua dan proses berhenti dengan

    OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
    already initialized.

Pemicunya BUKAN OpenCV, meskipun galatnya sering muncul tepat saat CLAHE atau
warpAffine dipanggil; OpenCV hanya kebetulan menjadi operasi berat pertama
sesudah torch dimuat.

Jalan keluar yang disarankan pesan galat itu sendiri, KMP_DUPLICATE_LIB_OK=TRUE,
dinyatakan Intel tidak aman dan dapat "silently produce incorrect results".
Pada proyek yang seluruh klaimnya bertumpu pada angka, itu tidak layak dipakai.

MKL_THREADING_LAYER=SEQUENTIAL menyelesaikannya dengan benar: MKL berhenti
menyalakan runtime OpenMP-nya sendiri. Ongkosnya BLAS NumPy menjadi satu utas,
dan di proyek ini ongkos itu praktis nol -- aljabar NumPy di sini hanya matriks
68 x 2, sedangkan beban berat ditangani torch yang punya threading sendiri.
Sebagai nilai tambah, pengukuran latensi CPU pada satu dan empat utas
(keputusan K9) menjadi lebih terkendali.

Dicatat juga di docs/status-dan-rencana.md Bagian 3.3 sebagai jebakan
lingkungan.
"""
from __future__ import annotations

import os

# setdefault, bukan penugasan langsung: kalau pemanggil sudah menetapkan
# nilainya sendiri, pilihan itu dihormati.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

LAPISAN_MKL = os.environ["MKL_THREADING_LAYER"]
