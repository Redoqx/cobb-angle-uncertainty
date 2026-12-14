# Amandemen protokol K1u: latih ulang pada lipatan komponen audit

Ditulis dan di-commit **sebelum** jaringan K1u dilatih (6 Desember 2026), sebagai jawaban atas
syarat 1 dan 3 review Revisi 4. Protokol asal: `docs/k1-protokol-konfirmatori.md`.

## Alasan
Audit radiograf kembar (`results/k1-duplikat.json`) menunjukkan bahwa nomor berkas bukan identitas
pasien: 33 citra uji K1 punya salinan di data latih. Pengeluaran sesudah pelatihan tidak menghapus
pengaruh salinan itu pada pelatihan.

## Yang berubah
1. **Kelompok** = komponen terhubung dari nomor berkas dan tautan citra dengan ≥ 12 inlier SIFT+RANSAC,
   ambang paling konservatif dari audit (221 komponen, terbesar 16 citra).
2. **Lipatan** `configs/split-k1u/` dibangkitkan `scripts/k1u_lipatan.py` dengan algoritme yang sama
   seperti K1 (benih baru 20261206). Latih, validasi, kalibrasi, dan uji tidak berbagi komponen.
3. **Penghentian dini** memakai daftar `validasi` pada berkas lipatan: komponen utuh, sekitar 10%
   citra latih (`scripts/train_hetero.py` membacanya bila ada).
4. **Seed.** Acuan 5, plafon 3, MC dropout 3 seperti K1; ResNet-50 3 (seed 0, 1, 2); deep ensemble 3
   realisasi dengan anggota acuan seed {1–4}, {5–8}, {9–12}. Total 110 jaringan
   (`scripts/k1u_latih.sh`). Bila waktu habis, tahap 1 (rancangan K1, 60 jaringan) didahulukan, dan
   apa pun yang belum selesai dilaporkan apa adanya.

## Yang tidak berubah
Lima hipotesis H1–H5, lima konfigurasi, statistik, 25 uji satu sisi dengan koreksi Holm, B = 4000
bootstrap klaster (klaster = komponen K1u), kuantil conformal yang dihitung ulang per resampling,
skor interval, kontrol, populasi sasaran (sudut acuan ≤ 90°), dan resep pelatihan.

## Pelaporan
- Hasil K1u dilaporkan sebagai **analisis utama naskah revisi**, dan hasil K1 dipertahankan sebagai
  putaran pertama. Kedua putaran ditampilkan berdampingan, termasuk keputusan yang berbeda.
- Korelasi dirata-ratakan atas seed seperti K1; ResNet-50 dan ensemble kini atas tiga realisasi.
- Citra yang sama dengan putaran eksploratif dan K1 dipakai lagi; K1u tetap analisis ulang internal,
  bukan konfirmasi independen.
- Analisis tambahan sesudah hasil K1u terlihat ditandai pasca-hoc.

## Adendum (6 Desember 2026, sebelum dijalankan): acuan kedua dan uji eksternal sintetis
Ditetapkan atas permintaan penulis sebagai pengganti sebagian syarat 2 (tidak ada dataset klinis kedua).

1. **Acuan Kordon** (`scripts/k3_kordon.py`). Citra dan prediksi K1u sama; sudut acuan diganti
   maksimum 136 pasangan pada anotasi ulang Kordon dkk. (`data/zenodo-curated`). Citra dengan anotasi
   tidak lengkap dikeluarkan. Ke-25 uji diulang dengan statistik yang sama. Catatan yang sudah diketahui
   sebelum hasil K1u: anotasi Kordon adalah koreksi atas sebagian citra (pada K1, 35 dari 475 citra uji
   berubah sudut utamanya), jadi ini uji ketahanan terhadap koreksi label, bukan acuan independen.
2. **Spinal-AI2024 subset 5** (`scripts/k3_spinal.py`). 1000 citra sintetis yang tidak pernah dipakai,
   diambil acak (benih 20261206). Jaringan K1u tidak dilatih ulang. H1, H3, H4, H5 diuji dengan
   statistik protokol, bootstrap atas citra, Holm atas 20 uji; interval conformal dikalibrasi pada
   kalibrasi AASCE. Ini uji eksternal sintetis di bawah pergeseran distribusi, bukan validasi klinis
   independen: citranya dibangkitkan model, lisensi repositori tidak dinyatakan, dan sumber data
   generatornya mungkin tumpang tindih dengan AASCE.

Catatan: sebelum K1u selesai, `k3_spinal.py` diuji sekali dengan lima jaringan acuan K1 (seed 0) untuk
memeriksa kode; berkas hasilnya dihapus dan tidak dipakai. Rancangan di atas tidak diubah sesudahnya.

## Pelaksanaan (dicatat sesudah selesai, 7 Desember 2026)
- Pelatihan dimulai 6 Des 14:00. Listrik padam pukul 17:04; 18 jaringan sudah tersimpan utuh (bobot
  hanya ditulis di akhir pelatihan). Dua jaringan yang terputus (`plafon-k0-seed1`,
  `p-resnet-k2-seed0`) dilatih ulang dari awal mulai 19:20. Tidak ada perubahan rancangan.
- Semua 110 jaringan selesai 7 Des 11:51 tanpa kegagalan; `k1u_pasca_latih.sh` selesai 12:44.
- Hasil: `results/k1u-utama.json`, `results/k1u-utama-kordon.json`, `results/k1u-kordon-kesepakatan.json`,
  `results/k1u-spinal.json`. Analisis sekunder yang dihitung ulang sesudah hasil terlihat (pasca-hoc,
  dengan kode yang sama seperti K1): `results/k1u/`.
- Koreksi (7 Des 2026): menurut makalah CurvNet, generator Spinal-AI2024 dilatih pada koleksi klinis
  privat (Spinal2023), bukan AASCE, dan sudut Cobb-nya hasil pelabelan semu oleh jaringan pendeteksi
  kontur. Kalimat "mungkin tumpang tindih dengan AASCE" di adendum digantikan keterangan ini di naskah.
  Rancangan dan analisis tidak berubah.
