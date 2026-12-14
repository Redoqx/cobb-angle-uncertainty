# K1 — Protokol Konfirmatori per Pasien

Ditulis 2026-11-30, SEBELUM pelatihan lipatan K1 dijalankan dan sebelum ada
angka K1. Commit berkas ini mendahului semua keluaran `results/k1/`.

## Mengapa
Reviewer (paper-diagnosis/Review) meminta independensi pasien. Nama berkas
AASCE memuat nomor + huruf (`...-215 B AP.jpg`). Citra bernomor sama adalah
pasien yang sama (dilihat langsung: seri follow-up, sebelum/sesudah operasi);
korelasi intragrup sudut utama 0,77 lawan 0,00 bila nomor diacak (97,5%: 0,15).
Pada pembagian beku, 59/100 citra kalibrasi dan 30/50 citra uji berbagi nomor
dengan citra latih. Semua hasil X1-X5 bertumpu pada pembagian itu dan
diperlakukan EKSPLORATIF. K1 adalah konfirmasinya.

## Data
- Kelompok = nomor berkas tanpa memandang tanggal (nomor sama pada tanggal
  berbeda digabung; konservatif). 17 berkas `coronal` dijadikan satu kelompok.
  Nomor adalah pengenal pasien yang DIDUGA; AASCE tidak memuat ID pasien.
- 5 lipatan berkelompok, diseimbangkan ukuran dan rerata keparahan
  (`scripts/k1_lipatan.py`, benih 20261130).
- Lipatan f = uji, f+1 = kalibrasi, sisanya latih. Tiga citra acuan > 90 derajat
  dikeluarkan dari uji dan kalibrasi, boleh dilatih (sama dengan K2/K2b).
- Populasi sasaran: citra AASCE dengan sudut acuan <= 90 derajat.

## Lengan dan seed
`dasar` seed 0-4; `plafon` dan `m-dropout` seed 0-2; `p-resnet` seed 0;
`m-ensemble` = `dasar` seed 1-4 per lipatan (satu realisasi). Resep pelatihan
tidak diubah. Penghentian dini memakai validasi internal acak di dalam latih.

## Hipotesis primer (H1-H5, masing-masing 5 lengan = 25 uji)
Sudut utama; satuan analisis citra, kelompok resampling pasien.
- H1  rho(sd_mc, |galat|) < benchmark ekspektasi model (selisih < 0)
- H2  rho(pasangan tetap) - rho(sd_mc resmi) > 0
- H3  rho(sd_mc, sudut acuan) < 0
- H4  MPIW ternormalisasi - MPIW konstan > 0, tingkat 90%
- H5  rho(sudut prediksi, |galat|) > 0
Statistik: rho Spearman di dalam lipatan, dirata-ratakan berbobot n antar
lipatan lalu antar seed (H4: rerata antar lipatan-seed). Sensitivitas: gabungan
semua lipatan.
Inferensi: bootstrap klaster pasien B = 4000, di dalam lipatan, indeks sama
antar lengan/seed/kondisi; H4 menghitung ulang kuantil dengan resampling klaster
set kalibrasi dan uji terpisah. Interval simultan max-|t| (5 lengan) per
hipotesis; p satu sisi terkoreksi Holm atas 25 uji.

## Sekunder
- Cakupan dan lebar 90/95% tiap skor (konstan, sd_mc, pasangan tetap,
  keparahan), dengan CI klaster, keseluruhan dan per tertil acuan.
- Ekuivalensi MPIW keparahan vs konstan: margin +/- 5 derajat (galat ukur
  klinis) , CI 90% klaster harus di dalam margin (TOST).
- Benchmark: sensitivitas terhadap bias galat, korelasi antar sudut vertebra,
  ekor berat; interval simulasi.
- Kebenaran-diketahui (K2): P_sejati = P_hat - e dengan e ditarik dari hukum
  yang diketahui; skor = sebaran hukum yang sama.
- Derau bersama (K3): residual penuh dari lipatan kalibrasi.
- Seed: rentang antar-seed `dasar`.

## Aturan pelaporan
Semua 25 uji dilaporkan, termasuk yang gagal. Bila hasil K1 bertentangan dengan
X1-X5, naskah mengikuti K1.
