# E4 — Conformal Lebar Konstan sebagai Baseline

Tanggal: 2026-11-16. Menjawab pertanyaan protokol Bagian 8: apakah skor
ketidakpastian menambah sesuatu di atas interval lebar konstan yang hanya
dikalibrasi dari residu? Skrip `scripts/e4_conformal_konstan.py` →
`results/e4-conformal-konstan.json`. Rancangan ditetapkan sebelum hasil dilihat
dan tertulis di kepala skrip.

## Rancangan singkat

- Dugaan titik sama, kalibrasi per sudut pada n = 100, uji beku n = 50.
  **Mutlak**: `ŷ ± q`. **Ternormalisasi** (metode naskah): `ŷ ± q·u`, dengan
  `u` = sd_mc sudut.
- Ukuran: PICP, MPIW, selisih MPIW (ternormalisasi − mutlak), cakupan per
  tertil keparahan (deskriptif), dan risiko selektif (MAE sudut utama sesudah
  merujuk citra dengan `u` tertinggi, dibandingkan dengan urutan acak dan
  oracle).
- Ketidakpastian: (1) bootstrap 5.000 ID citra uji, berpasangan, dengan q
  tetap, untuk semua lengan; (2) **bootstrap ganda** 2.000 replikasi untuk
  lengan Linux, yang mencuplik ulang ID kalibrasi dan uji lalu mem-fit ulang q
  sehingga derau kuantil dari n = 100 ikut terhitung.
- **Pemeriksaan lolos:** PICP/MPIW yang dihitung ulang sama persis dengan blok
  `conformal` JSON di 40 lengan-seed. q yang di-fit dari sd_mc kalibrasi hasil
  cache (jalur `rambatkan`, `rng(seed)`) sama persis dengan q di JSON untuk
  semua lengan Linux. Angka naskah tereproduksi: 33,97 lawan 26,91° (90%),
  48,91 lawan 38,54° (95%).

## Hasil 1 — interval ternormalisasi selalu lebih lebar

Sudut utama, T = rerata 5 seed; CI dari bootstrap uji, dan untuk Linux juga
dari bootstrap ganda.

| Lengan | MPIW 90% n / a | Selisih [CI uji] | CI ganda | MPIW 95% n / a | Selisih [CI uji] | CI ganda |
|---|---|---|---|---|---|---|
| **Windows hetero** (naskah) | 33,97 / 26,91 | **+7,06** [+4,34, +10,03] | — | 48,91 / 38,54 | **+10,36** [+6,49, +14,57] | — |
| Windows dropout | 34,52 / 31,08 | +3,44 [+1,68, +5,33] | — | 48,96 / 42,57 | +6,39 [+3,87, +9,07] | — |
| Windows ensemble | 29,54 / 25,33 | +4,21 [+2,19, +6,39] | — | 40,18 / 32,15 | +8,04 [+5,31, +11,01] | — |
| Linux hetero | 41,16 / 31,26 | +9,90 [+6,87, +13,20] | [+2,76, +15,99] | 53,98 / 39,24 | +14,74 | [+7,52, +25,85] |
| Linux dropout | 34,83 / 31,92 | +2,91 [+0,83, +5,18] | [+0,61, +8,29] | 46,57 / 40,76 | +5,80 | [+0,86, +15,26] |
| Linux ensemble | 34,38 / 28,56 | +5,82 [+3,43, +8,19] | [−0,17, +17,23] | 48,98 / 37,96 | +11,01 | [−0,54, +20,21] |
| `plafon` | 38,98 / 29,84 | +9,14 | [+2,35, +15,10] | 55,22 / 37,51 | +17,71 | [+6,16, +24,30] |
| `p-resnet` | 36,19 / 27,88 | +8,31 | [+2,77, +13,78] | 48,75 / 37,46 | +11,29 | [+5,19, +17,89] |

PICP kedua metode berada dalam ±1 galat baku dari nominal (0,90–0,96) di semua
lengan. Ternormalisasi lebih lebar pada 39 dari 40 kombinasi lengan-seed di
tingkat 90%. Satu-satunya CI ganda yang memuat nol adalah ensemble Linux, dan
itu pun hanya sedikit (P(n < a) = 0,03).

**Kesimpulan 1:** pada cakupan yang sama, membagi residu dengan `u` membuat
interval **lebih lebar 3–18°**, bukan lebih sempit. Ini memperkuat klaim kedua
IV-D naskah: sekarang ada CI per citra, ada derau kuantil kalibrasi, dan
hasilnya terulang di delapan lengan.

## Hasil 2 — lebar bergeser ke arah yang salah

Contoh dari lengan naskah (Windows hetero), 90%, menurut tertil keparahan
(sudut acuan utama):

| Tertil acuan | PICP ternorm. | PICP mutlak | Lebar ternorm. | Lebar mutlak |
|---|---:|---:|---:|---:|
| 8,6–27,7° | 1,000 | 1,000 | 38,3° | 26,9° |
| 29,2–41,6° | 0,925 | 0,900 | 34,7° | 26,9° |
| 42,2–81,4° | **0,812** | **0,812** | 29,0° | 26,9° |

Pola ini muncul di semua lengan. Interval ternormalisasi **paling lebar pada
kasus ringan**, yang sudah tercakup penuh, dan **paling sempit pada kasus
berat**, yang cakupannya sekitar 0,81 di kedua metode. Ini adalah pembalikan
sebaran–keparahan dari E1 dalam bentuk yang terbaca klinis. Lebar tambahan
dihabiskan di tempat yang tidak membutuhkannya. (Deskriptif: n ≈ 17 per
tertil, dan conformal tidak menjamin cakupan bersyarat.)

## Hasil 3 — `u` tidak berguna untuk merujuk kasus

Risiko selektif sudut utama, lengan naskah:

| Dirujuk | MAE tersisa, urut `u` | Acak | Oracle |
|---:|---:|---:|---:|
| 10% | 6,17° | 5,97° | 4,42° |
| 20% | 6,21° | 5,97° | 3,65° |
| 30% | 6,28° | 5,97° | 3,07° |
| 50% | 6,55° | 5,97° | 2,11° |

Merujuk menurut `u` membuat MAE sisa **naik**, bukan turun, karena yang
dirujuk adalah kasus ringan dengan sebaran besar. AURC relatif terhadap acak
(negatif berarti membantu):

| Lengan | AURC − acak [CI uji] | Seed negatif | Oracle |
|---|---|---:|---:|
| Windows hetero | +0,28 [−0,42, +1,28] | 1/5 | −3,39 |
| Windows dropout | +0,44 [−0,81, +2,02] | 1/5 | −4,19 |
| Windows ensemble | −0,23 [−0,99, +0,64] | 4/5 | −3,08 |
| Linux hetero | +0,46 [−0,34, +1,44] | 0/5 | −3,69 |
| Linux dropout | +0,24 [−0,90, +1,78] | 2/5 | −3,89 |
| Linux ensemble | +0,78 [−0,37, +2,08] | 0/5 | −3,48 |
| `plafon` | +0,13 [−0,53, +0,94] | 2/5 | −3,70 |
| `p-resnet` | +0,65 [−0,09, +1,37] | 0/5 | −3,31 |

Tidak satu pun lengan lebih baik dari acak (semua CI memuat nol), tujuh dari
delapan titik estimasinya lebih buruk dari acak, dan jarak ke oracle 3–4°.
Satu-satunya titik negatif (Windows ensemble, −0,23) masih jauh di dalam
derau.

## Akibat untuk naskah (W1)

1. **Klaim kedua IV-D tetap, dan kini lebih kuat.** Tambahkan CI selisih MPIW
   (bootstrap citra), dan sebutkan bahwa hasilnya terulang di delapan lengan
   dan tahan terhadap derau kuantil kalibrasi.
2. **Rekomendasi praktis bisa ditulis tegas:** pada data ini, conformal
   lebar konstan mendominasi. Cakupannya sama dan intervalnya lebih sempit,
   jadi ia adalah baseline yang harus dikalahkan, dan metode ternormalisasi
   tidak mengalahkannya.
3. **Hasil 2 adalah ilustrasi klinis pembalikan** yang lebih mudah dibaca
   daripada ρ. Cocok sebagai satu kalimat atau satu baris tabel di IV-D atau
   Diskusi, dengan label deskriptif.
4. **Hasil 3 menopang IV-F/Diskusi "Reading the Width"**: `u` tidak memberi
   nilai triase. Tulis "no better than random referral", bukan "harmful":
   arah titiknya buruk, tetapi CI memuat nol.
5. Batasan yang wajib ikut: n uji 50, satu dataset, cakupan per sudut bukan
   serentak, dan tertil keparahan hanya deskriptif.
