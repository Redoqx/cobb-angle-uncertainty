# X5 — Skor Ketidakpastian Alternatif lawan Lebar Konstan

Tanggal: 2026-11-22. Skrip `scripts/x5_skor_alternatif.py` →
`results/x5-skor-alternatif.json`. Rancangan ditetapkan sebelum X5 dilihat.
Pemeriksaan sd_mc terhadap naskah lolos.

**Pertanyaan.** X1–X3 menunjuk operator maksimum sebagai lokasi kegagalan.
Apakah skor yang memperhitungkan pasangan vertebra secara eksplisit memulihkan
keadaptifan? Dan adakah skor per citra yang mengalahkan lebar konstan?

Skor yang diuji (semuanya tersedia saat inferensi):

| Skor | Definisi |
|---|---|
| `sd_mc` | sebaran Monte Carlo naskah |
| `sd_tetap` | sd analitik pasangan argmax μ̂ (metode delta, X2) |
| `sd_identitas` | `sd_tetap` ditambah varians komponen pemilihan pasangan di cuplikan |
| `keparahan` | ŷ + 10°, dengan offset dipilih a priori |
| `konstan` | u = 1 (patokan) |

## 1. Peringkat galat sudut utama (gabung, n = 150)

| Lengan | sd_mc | sd_tetap | sd_identitas | **keparahan (ŷ + 10)** |
|---|---|---|---|---|
| `dasar` | −0,103 | −0,058 | −0,092 | **+0,115 [+0,00, +0,22]** |
| `plafon` | −0,054 | +0,006 | −0,029 | **+0,155 [+0,04, +0,25]** |
| `p-resnet` | −0,186 | +0,045 | −0,086 | **+0,137 [+0,02, +0,25]** |
| `m-dropout` | −0,018 | −0,025 | −0,057 | **+0,139 [+0,01, +0,27]** |
| `m-ensemble` | −0,252 | −0,130 | −0,159 | **+0,219 [+0,06, +0,37]** |

- **Skor yang sadar pasangan tidak memulihkan keadaptifan terhadap galat
  resmi.** `sd_tetap` memang memeringkat galat sudut *pasangan itu* (X1b,
  X2), tetapi tidak memeringkat galat sudut Cobb. Menambahkan komponen
  pemilihan (`sd_identitas`) justru menurunkannya, karena komponen itu
  mewarisi pembalikan X3.
- **Satu-satunya skor per citra yang memeringkat galat adalah sudut prediksi
  itu sendiri**, dengan CI di atas nol di kelima lengan. Galat bersifat
  heteroskedastik menurut keparahan, dan informasi itu tersedia tanpa kepala
  ketidakpastian apa pun.

## 2. Conformal ternormalisasi (kalibrasi 100, uji 50), 90%

Selisih MPIW terhadap lebar konstan, dalam derajat. Rentang dalam kurung siku
adalah CI bootstrap ganda.

| Lengan | sd_mc | sd_tetap | keparahan |
|---|---|---|---|
| `dasar` | +9,9 [+3,3, +16,9] | +19,8 | +3,8 [−1,8, +11,5] |
| `plafon` | +9,1 [+2,8, +14,4] | +7,3 | +1,5 [−3,8, +8,9] |
| `p-resnet` | +8,3 [+3,1, +14,1] | +7,3 | +0,7 [−4,8, +7,1] |
| `m-dropout` | +2,9 [+0,3, +7,7] | +4,6 | +0,2 [−5,3, +13,8] |
| `m-ensemble` | +5,8 [+0,2, +18,4] | +7,6 | +4,5 [−3,8, +15,3] |

Cakupan per tertil keparahan pada 90%:

| Lengan | konstan: ringan / berat | keparahan: ringan / berat |
|---|---|---|
| `dasar` | 1,00 / 0,80 | 0,98 / 0,89 |
| `plafon` | 0,98 / 0,80 | 0,92 / 0,84 |
| `p-resnet` | 0,96 / 0,82 | 0,78 / 0,89 |
| `m-dropout` | 0,99 / 0,78 | 0,89 / 0,85 |
| `m-ensemble` | 1,00 / 0,88 | 0,94 / 0,88 |

- **Tidak ada skor yang lebih sempit dari lebar konstan.** Skor berbasis σ̂
  lebih lebar 3–20°, dan untuk `sd_mc` CI bootstrap gandanya di atas nol di
  semua lengan.
- **Skor keparahan setara dengan lebar konstan** dalam rerata lebar: +0,2
  sampai +4,5°, dengan CI ganda memuat nol di semua lengan. Bedanya ada pada
  sebaran lebar. Interval untuk kurva ringan ≈ 21°, untuk kurva berat
  ≈ 42–48°. Cakupan tertil berat naik dari 0,78–0,82 ke 0,84–0,89 di empat
  lengan; `m-ensemble` tetap 0,88. Imbalannya, cakupan tertil ringan turun,
  dan pada `p-resnet` sampai 0,78.
- Sensitivitas offset (eksploratif): offset 20 sedikit lebih sempit dari
  konstan pada 90% di tiga lengan (−0,7 sampai −1,2°), sedangkan offset 5 lebih
  lebar. Arahnya tidak berubah, dan offset tidak disetel.

## Akibat untuk naskah diagnosis

1. Eksperimen lanjutan 2 di kerangka ("ketidakpastian identitas pasangan")
   sudah dijalankan dalam bentuk sederhana, dan hasilnya **negatif**.
   Memperhitungkan pemilihan pasangan pada skor turunan σ̂ tidak memulihkan
   keadaptifan.
2. Rekomendasi naskah diperkuat dengan bukti tambahan. Setiap skor
   ketidakpastian per citra untuk sudut Cobb wajib dibandingkan dengan **dua
   patokan bebas UQ**: lebar konstan dan lebar sebanding sudut prediksi. Pada
   data ini, kepala ketidakpastian kalah dari keduanya.
3. Pesan diskusi: informasi yang benar-benar memeringkat galat sudut resmi
   adalah keparahan, yaitu sifat target, bukan sifat landmark. Ini cocok
   dengan dekomposisi X1b: galat didominasi suku kemiringan pada pasangan
   terpilih, yang membesar pada kurva berat.
4. Batasan: offset 10° dipilih a priori tetapi tetap pilihan. Uji n = 50
   untuk conformal; CI ganda lebar.
