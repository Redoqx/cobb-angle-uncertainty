# X2 — Mata Rantai Orientasi per Vertebra

Tanggal: 2026-11-17. Skrip `scripts/x2_mata_rantai_orientasi.py` →
`results/x2-mata-rantai-orientasi.json`. Rancangan ditetapkan sebelum X2
dilihat, tetapi sesudah X1/X1b.

**Pertanyaan.** Sudut hanya peka terhadap orientasi 17 vektor kanan−kiri (E2).
Baris 1a Tabel X (+0,27) menguji σ̂ terhadap galat **posisi**. Apakah komponen
σ̂ yang tegak lurus vektor kemiringan, yaitu τ = sd kemiringan tersirat
menurut metode delta, memeringkat galat **kemiringan** δ per vertebra?

## Hasil (subset gabung, n = 150 citra × 17 vertebra; uji n = 50 searah)

| Lengan | (a) τ ~ \|δ\| gabungan | (b) dalam citra | (c) pasangan tetap | plafon (c) | (d) σ̂ ~ galat posisi | (e) galat posisi ~ \|δ\| |
|---|---|---|---|---|---|---|
| `dasar` | +0,018 [−0,02, +0,06] | −0,025 | **+0,157 [+0,07, +0,24]** | +0,28 | +0,306 | +0,165 |
| `plafon` | +0,067 [+0,03, +0,10] | +0,007 | **+0,213 [+0,10, +0,31]** | +0,28 | +0,322 | +0,178 |
| `p-resnet` | +0,154 [+0,11, +0,19] | +0,059 | **+0,236 [+0,14, +0,32]** | +0,27 | +0,362 | +0,207 |
| `m-dropout` | +0,016 | −0,024 | **+0,124 [+0,02, +0,22]** | +0,24 | +0,172 | +0,154 |
| `m-ensemble` | +0,005 | −0,034 | −0,051 [−0,21, +0,11] | +0,28 | +0,277 | +0,188 |

Plafon (a), yaitu kalibrasi sempurna per vertebra: +0,30 sampai +0,33.

Validasi metode delta: τ analitik lawan sd kemiringan dari 1.000 cuplikan
memberi ρ = 0,994–0,998, dengan rasio median 1,005–1,023. **Sebaran kemiringan
per vertebra dapat dihitung tertutup dari σ̂**, sehingga bagian teori naskah
tidak butuh Monte Carlo.

## Empat temuan

1. **Rantainya putus di antara galat posisi dan galat kemiringan.**
   - σ̂ memeringkat galat posisi per vertebra dengan baik: +0,17 sampai
     +0,36 gabungan, dan +0,09 sampai +0,46 di dalam citra. Ini mereplikasi
     baris 1a pada tingkat vertebra.
   - Galat posisi hanya lemah memeringkat galat kemiringan (+0,15 sampai
     +0,21; di dalam citra +0,05 sampai +0,09).
   - Sebabnya mengikuti invariansi E2: sebagian besar galat posisi bersifat
     bersama (translasi vertebra), dan komponen itu tidak masuk ke sudut.
2. **σ̂ tidak tahu vertebra mana yang miring salah.** Pada tingkat vertebra,
   τ ~ |δ| ≈ 0 di empat lengan, dan di dalam citra ≈ 0 di semua lengan,
   padahal plafonnya ≈ +0,30. Pengecualiannya `p-resnet` (+0,15). Informasi
   yang dimiliki σ̂ adalah besaran **per citra** ("citra ini sulit"), bukan
   alokasi per vertebra.
3. **Pada tingkat citra dan pasangan tetap, informasi itu ada.** ρ = +0,12
   sampai +0,24 di empat lengan, atau 45–89% plafonnya. Ini mereplikasi
   X1b-b (+0,15 sampai +0,24) secara analitik, tanpa pencuplikan.
   `m-ensemble` tetap gagal.
4. **σ̂ terlalu lebar untuk orientasi, 2–4 kali lipat.** RMS |δ| / RMS τ =
   0,32–0,45 (gabung). Cakupan ±1τ adalah 76–95%, padahal nominalnya 68%.
   Pengecualiannya MC dropout (rasio 1,08, cakupan 64%). Asumsi kovarians
   diagonal menganggap galat keempat titik vertebra independen, padahal
   galatnya sangat berkorelasi positif. Korelasi itu saling meniadakan dalam
   selisih kanan−kiri, sehingga galat kemiringan nyata jauh lebih kecil dari
   tersirat. Inilah sebagian penjelasan mengapa q conformal kecil dan
   interval ternormalisasi tetap lebar (E4).

## Akibat untuk naskah diagnosis

- Rantai lengkapnya sekarang bisa ditulis sebagai berikut:

  σ̂ → galat posisi (**ada**) → galat kemiringan (**lemah**: komponen
  translasi tidak masuk) → galat sudut pasangan tetap (**ada pada tingkat
  citra**, dekat plafon) → galat sudut Cobb resmi (**hilang**: operator
  maksimum, X1b).
- Ada dua lokasi kehilangan:
  1. ketidaksesuaian posisi lawan orientasi, yang menjelaskan mengapa σ̂
     tidak tahu vertebra mana yang salah;
  2. operator maksimum.
  Lokasi kedua dominan untuk target resmi.
- Pembenaran tambahan untuk rekomendasi "estimasi ketidakpastian pada
  besaran yang menentukan definisi". Kepala yang memprediksi ketidakpastian
  **kemiringan** per vertebra, atau kovarians penuh empat titik, akan
  menghindari lokasi 1, tetapi tetap tidak menghindari lokasi 2.
- Kovarians yang dipelajari tetap belum diuji. Temuan 4 memberi alasan
  kuantitatif mengapa kovarians itu penting.
