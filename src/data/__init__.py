"""Pemuatan dan praproses data AASCE.

Lingkungan ini punya jebakan OpenMP yang mematikan proses saat NumPy memanggil
BLAS sesudah torch dimuat. Penjelasan lengkap dan penanganannya ada di
`src/runtime.py`, yang harus diimpor lebih dulu oleh skrip titik masuk.
"""
