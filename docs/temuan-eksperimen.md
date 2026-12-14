# Catatan Temuan Eksperimen

Lajur tunggal untuk **setiap angka yang sudah terukur** di proyek ini, beserta
berkas sumbernya dan status klaimnya. Dibuat 2026-11-03, sebelum perombakan
naskah, supaya perombakan itu bekerja dari satu daftar dan bukan dari ingatan.

**Diperbarui 2026-11-04.** Keempat utang perkakas dilunasi (Bagian 7), dan
membangkitkan angkanya ulang lewat skrip tetap menemukan dua hal:

1. Satu kesalahan saya sendiri. p = 0,037 pada urutan dosis T9 adalah p
   asimtotik yang tidak sah pada n = 5; p eksaknya 0,083 dua sisi dan 0,042
   satu sisi. Kesimpulan "sejalan, bukan diputuskan" tidak berubah, angkanya
   berubah.
2. Satu temuan baru, T17. Arah bias interval mentah pra-conformal
   **bergantung lengan** (0,660 sampai 0,944 pada nominal 0,90), padahal
   Section Metode menuliskannya sebagai sifat metode. Angka naskahnya sendiri
   mereproduksi; generalisasinya yang harus dilepas.
3. Satu cacat, T18. `eval_uncertainty.py` tidak membenihi RNG torch, jadi
   eval MC dropout tidak dapat diulang: ρ bergeser sampai 0,076 dan MPIW95
   sampai 5,0 antar dua jalan yang perintahnya identik. Sudah diperbaiki dan
   diverifikasi bit-identik, lengan dropout dibangkitkan ulang, dan satu
   "selisih signifikan" di T16 ternyata artefaknya.

**Diperbarui 2026-11-03 malam.** Setiap lengan yang bobotnya hanya ada di
Windows sudah dilatih ulang di mesin ini (Bagian 1 dan T16). Itu mengubah dua
hal yang penting: lengan terkurasi — pengamatan lawan terbesar bagi mekanisme
T7 — ternyata punya penjelasan sendiri, dan `ensemble` ternyata tidak
mereproduksi sama sekali. T9 ditulis ulang karena itu.

Bedanya dengan dokumen lain:

- [`tindak-lanjut-review.md`](tindak-lanjut-review.md) menjejak **temuan
  tinjauan** A1–A11/B1–B12/C: apa yang diminta, apa yang sudah dibalas.
- Berkas ini menjejak **temuan eksperimen**: apa yang diukur, berapa, dari
  berkas apa, dan sejauh mana ia menopang klaim. Satu temuan tinjauan bisa
  menghasilkan beberapa baris di sini, dan beberapa baris di sini tidak berasal
  dari tinjauan sama sekali.
- [`kb-skoliosis-cobb-angle.md`](kb-skoliosis-cobb-angle.md) tetap dokumen
  rujukan arah penelitian dan daftar yang tidak boleh diklaim.

Ini mengisi slot "Catatan eksperimen (log hasil per seed)" yang
[`peta-dokumen.md`](peta-dokumen.md) tandai belum ada.

---

## 0. Aturan baca

1. **Setiap angka di bawah ini dihitung ulang dari `results/*.json` pada
   2026-11-03**, bukan disalin dari naskah atau dari catatan lama. Yang tidak
   bisa dihitung ulang ditandai sebagai begitu.
2. `±` selalu **simpangan baku antar seed** (n = 5), bukan galat baku, bukan
   selang kepercayaan. Lengan pilot bernilai satu seed dan ditandai.
3. Uji berpasangan selalu **atas 5 seed yang sama** (`scipy.stats.ttest_rel`),
   dengan Wilcoxon sebagai cadangan. n = 5, jadi p kecil pun lemah; yang
   dibaca adalah arah dan konsistensi tandanya.
4. `n` pada korelasi per citra adalah **50**, bukan 250. Angka yang dihitung
   atas 250 pasangan citra–seed ditandai eksplisit dan p-nya optimistis
   (lihat T4). Untuk lengan **ensemble** bahkan n = 1: kelima barisnya memakai
   empat anggota yang sama dan hanya berbeda seed pencuplikan MC, jadi ±-nya
   bukan sebaran pelatihan dan uji berpasangan atasnya tidak sah.
5. **Awalan nama lengan.** `m-` berarti dilatih di mesin ini sebagai pasangan
   lengan Windows yang bobotnya hilang (Bagian 1); `p-` berarti pilot tuas A6;
   `ulang00..09` berarti sepuluh pembagian ulangan untuk daya uji A3. Berkas
   tanpa awalan (`seed*`, `kurasi-*`, `dropout-*`) adalah keluaran Windows yang
   masih menjadi sumber tabel naskah.
6. **Satuan.** `log_var` dan `sigma` keluaran kepala bersatuan **ternormalisasi
   kanvas** (koordinat dibagi `SKALA = (384, 1024)`). `sigma_kanvas_*` di JSON
   sudah dikalikan balik ke piksel kanvas. Galat landmark dilaporkan dalam
   **piksel citra asli**. Mencampur ketiganya adalah cara paling cepat salah di
   proyek ini — satu temuan tinjauan (A5) gugur justru karena itu.

Cara memeriksa ulang isi dokumen ini:

```
conda run -n skoliosis python -I scripts/ringkas_hasil.py     # tabel induk
conda run -n skoliosis python -I scripts/tabel_naskah.py      # angka naskah
conda run -n skoliosis python -I scripts/kontrol_rantai_terkoreksi.py --tag dasar
conda run -n skoliosis python -I scripts/mekanisme_pembalikan.py
conda run -n skoliosis python -I scripts/daya_uji_null.py
```

---

## 1. Provenans — mesin dan bobot, dibaca lebih dulu

Ini menentukan angka mana yang boleh dibandingkan dengan angka mana.

Bobot lengan lama dilatih di Windows dan **tidak ada di repositori** — hanya
JSON keluarannya yang selamat. Pada 2026-11-03 setiap lengan itu dilatih ulang
di mesin ini supaya ada satu himpunan yang utuh dan dapat diaudit. Awalan `m-`
berarti "mesin ini"; **tidak ada berkas lama yang ditimpa.**

| Lengan lama (Windows) | Pasangan di mesin ini | Isi | Bobot `.pt` |
|---|---|---|---|
| `t4/seed*` → Tabel I | `t4/dasar-*` | hetero, NLL, anotasi asli | ada |
| `t4/kurasi-*` → Tabel III | `t4/m-kurasi-*` | hetero, anotasi terkurasi | ada |
| `t4/dropout-*` | `t4/m-dropout-*` | titik tunggal, MSE, dropout 0,2 | ada |
| `t3/seed*` → pembanding B10 | `t3/m-seed*` | titik tunggal | tidak disimpan skripnya |
| `t5t7/ensemble-*` | `t5t7/m-ensemble-*` | 4 anggota dari `dasar-seed1..4` | memakai `dasar-*` |
| `efisiensi*.json` | `efisiensi*-linux.json` | latensi CPU satu utas | — |
| `plafon*`, `p-*`, `ulang*` | — | hanya pernah ada di mesin ini | ada |

Uji asap mendahului jalan panjangnya: ketiga konfigurasi mereproduksi cacah
parameter lengan Windows persis (1.836.848 untuk hetero dan terkurasi;
1.418.920 untuk titik tunggal dan dropout), jadi bendera CLI-nya benar.

Konsekuensinya untuk pembacaan angka:

- **Tiga dari empat keluarga mereproduksi, satu tidak.** Rinciannya di T16.
  Yang tidak: `ensemble`.
- Semua pembandingan tuas dan semua analisis lintas-lengan sekarang dibuat
  **di dalam himpunan mesin ini** (`dasar`, `plafon`, `p-*`, `m-*`), tidak
  melintas ke `seed*`/`kurasi*`/`dropout*`.
- `spearman_per_citra` 0,343 (Windows, `seed*`) lawan 0,273 (Linux, `dasar*`)
  adalah selisih **mesin + revisi kode**, bukan selisih perlakuan. Angka 0,343
  yang dikutip tinjauan di A2 karena itu spesifik-mesin.
- Latensi lama (`results/efisiensi.json`) diukur di Windows 10 build 26200,
  satu utas CPU; versi mesin ini ada di `efisiensi-linux.json`. Keduanya
  berbeda dan **naskah harus memilih** — lihat T14.
- Kebetulan yang jangan "diperbaiki": galat landmark `dasar-seed0` adalah
  **59,77 px**, persis sama dengan rerata 5 seed lengan `seed*`. Baris pilot
  "Reference arm 6,07 / 59,77" di `tab:capacity` benar apa adanya — 6,07 dan
  59,77 keduanya milik `dasar-seed0`.

---

## 2. Tabel induk — pelatihan (`results/t4/`)

Lima seed kecuali yang ditandai pilot. Galat landmark dalam piksel citra asli.

| Lengan | MAE utama | MAE gabungan | SMAPE | Galat landmark | ρ(σ, galat lm) per citra | Param |
|---|---|---|---|---|---|---|
| `seed` (Tabel I, Windows) | 5,97 ± 0,46° | 6,51 ± 0,48° | 15,63 ± 1,07 | 59,77 ± 2,03 | 0,343 ± 0,114 | 1,84 M |
| `dasar` (acuan Linux) | 6,65 ± 1,16° | 6,59 ± 0,65° | 16,59 ± 2,02 | 60,60 ± 1,53 | 0,273 ± 0,098 | 1,84 M |
| `plafon` (log-var 4→14) | 7,01 ± 1,10° | 7,06 ± 1,02° | 17,02 ± 2,09 | 60,98 ± 2,19 | 0,272 ± 0,140 | 1,84 M |
| `p-resnet` (ResNet-50) | 6,59 ± 0,39° | 6,85 ± 0,27° | 17,03 ± 0,98 | **58,15 ± 1,98** | 0,272 ± 0,068 | 24,61 M |
| `kurasi` (label terkurasi) | 5,93 ± 0,47° | 6,47 ± 0,29° | 16,41 ± 1,09 | **44,18 ± 0,72** | 0,231 ± 0,057 | 1,84 M |
| `dropout` (titik tunggal, rugi MSE, dropout 0,2) | 7,78 ± 0,99° | 7,34 ± 0,49° | 18,47 ± 1,17 | 64,16 ± 3,23 | — | 1,42 M |
| `m-kurasi` (ulang di mesin ini) | 6,12 ± 0,54° | 6,45 ± 0,44° | 16,36 ± 1,16 | 44,35 ± 0,66 | — | 1,84 M |
| `m-dropout` (ulang di mesin ini) | 7,29 ± 0,37° | 7,33 ± 0,53° | 18,57 ± 1,13 | 62,45 ± 2,11 | — | 1,42 M |
| `t3/seed*` titik tunggal (Windows) | 7,29 ± 0,73° | 7,11 ± 0,33° | 17,92 ± 1,34 | 63,09 ± 1,01 | — | 1,42 M |
| `t3/m-seed*` titik tunggal (mesin ini) | 7,50 ± 0,75° | 7,45 ± 0,56° | 18,28 ± 1,51 | 63,36 ± 4,13 | — | 1,42 M |
| `p-lantai` (−10→−20) *pilot* | 5,59° | 6,71° | 16,55 | 58,74 | 0,136 | 1,84 M |
| `p-petak16` (16×6) *pilot* | 6,10° | 7,29° | 17,59 | 63,63 | 0,390 | 4,34 M |
| `p-petak24` (24×9) *pilot* | 7,17° | 7,82° | 18,87 | 68,16 | 0,266 | 8,52 M |
| `p-gabung` (16×6 + −20) *pilot* | 7,22° | 7,00° | 17,17 | 65,01 | 0,400 | 4,34 M |

Rincian parameter konsisten di seluruh lengan MobileNet: backbone 927.008 +
leher 73.984 + kepala 835.856 = **1.836.848**, persis angka naskah. ResNet-50:
23.508.032 + 262.400 + 835.856 = **24.606.288** (13,4×). Kepala titik tunggal
lebih kecil (417.928) karena tanpa cabang varians.

## 3. Tabel induk — perambatan dan conformal (`results/t5t7/`)

| Lengan | Sumber σ | ρ(σ, galat sudut utama) | Galat kalibrasi | MPIW 95% utama (ternorm / mutlak) | Lebar mentah 95% | Cakupan serentak 90 / 95 |
|---|---|---|---|---|---|---|
| `seed` | hetero | −0,044 ± 0,162 | 0,0595 ± 0,0186 | 48,91 ± 5,98 / 38,54 ± 4,24 | 29,67 ± 8,03 | 0,81 / 0,90 |
| `dasar` | hetero | −0,040 ± 0,052 | 0,0770 ± 0,0062 | 53,98 ± 4,61 / 39,24 ± 5,39 | 35,38 ± 4,90 | 0,87 / 0,92 |
| `plafon` | hetero | −0,022 ± 0,047 | 0,0687 ± 0,0230 | 55,22 ± 3,85 / 37,51 ± 5,45 | 32,92 ± 5,15 | 0,84 / 0,92 |
| `p-resnet` | hetero | **−0,216 ± 0,077** | **0,0479 ± 0,0071** | 48,75 ± 1,90 / 37,46 ± 5,92 | 42,21 ± 2,91 | 0,84 / 0,90 |
| `kurasi` | hetero | **+0,011 ± 0,117** | 0,0601 ± 0,0078 | **34,71 ± 0,89** / 34,88 ± 3,23 | 17,74 ± 2,26 | 0,82 / 0,92 |
| `dropout` | MC dropout, k = 50 | +0,044 ± 0,149 | 0,0593 ± 0,0080 | 48,96 ± 2,86 / 42,57 ± 2,94 | 20,25 ± 1,35 | 0,84 / 0,94 |
| `ensemble` | 4 anggota (Windows) | +0,027 ± 0,062 | 0,0689 ± 0,0094 | 40,18 ± 1,26 / 32,15 ± 1,69 | 36,86 ± 1,41 | 0,87 / 0,92 |
| `m-kurasi` | hetero | **+0,108 ± 0,081** | 0,0565 ± 0,0149 | 34,97 ± 2,75 / 36,25 ± 5,21 | 15,91 ± 2,42 | 0,85 / 0,92 |
| `m-dropout` | MC dropout, k = 50 | −0,034 ± 0,170 | 0,0627 ± 0,0162 | 46,57 ± 5,82 / 40,76 ± 3,55 | 19,70 ± 1,57 | 0,85 / 0,94 |
| `m-ensemble` | 4 anggota (`dasar-1..4`) | **−0,219 ± 0,007** | 0,0561 ± 0,0017 | 48,98 ± 0,67 / 37,96 | 40,10 ± 0,13 | 0,85 / 0,92 |

MPIW 95% ternormalisasi untuk ketiga sudut (utama / atas / bawah):

| Lengan | utama | atas | bawah |
|---|---|---|---|
| `seed` | 48,91 ± 5,98 | 43,92 ± 4,98 | 58,67 ± 4,74 |
| `dasar` | 53,98 ± 4,61 | 49,11 ± 4,43 | 56,88 ± 6,64 |
| `p-resnet` | 48,75 ± 1,90 | 44,04 ± 6,65 | 52,23 ± 8,75 |
| `kurasi` | 34,71 ± 0,89 | 43,82 ± 2,15 | 56,63 ± 2,68 |
| `ensemble` | 40,18 ± 1,26 | 50,57 ± 2,74 | 55,14 ± 4,21 |

---

## 4. Temuan, satu per satu

Status memakai empat label saja:

- **TEGUH** — terukur, diperiksa ulang, tidak ada pengamatan yang melawannya.
- **SEJALAN** — datanya mendukung, tetapi ada perancu atau daya ujinya kecil;
  tidak boleh ditulis sebagai sebab-akibat.
- **GUGUR** — diuji dan dibantah; tidak boleh muncul lagi sebagai penjelasan.
- **TERBUKA** — belum diukur.

### T1 — Geometri Cobb diverifikasi sebelum apa pun dibangun — **TEGUH**

MAE 0,218° atas 481 sudut acuan, median 0,002°, korelasi 0,9898, dan 95,8%
citra cocok dalam 0,01°. Permutasi landmark terbaik MAE 0,218° lawan berikutnya
9,13° — tidak ambigu. Sumber: `docs/kb-skoliosis-cobb-angle.md` §454,
uji diri `src/geometry/cobb.py`. Sisa galatnya hampir seluruhnya dari 14 citra
yang tercatat di `docs/anomali-data.md`.

### T2 — Jepitan log-varians: plafonnya mati, lantainya yang mengikat — **TEGUH**

Jepitan `[-10, 4]` di `src/models/losses.py`. Dalam satuan piksel kanvas sumbu
y (×1024): plafon σ ≤ **7566 px**, lantai σ ≥ **6,90 px**. Pada sumbu x (×384)
lantainya 2,59 px.

Diukur langsung pada **30 bobot** (6800 koordinat per bobot, data uji):

| Lengan | di atas plafon | di bawah lantai |
|---|---|---|
| `dasar` (5 seed) | **0,0% semua** | 35,9 / 6,8 / 4,6 / 0,0 / 0,0% (rerata 9,5%) |
| `plafon` (5 seed, plafon 14) | 0,0% semua | 39,3 / 40,7 / 2,0 / 4,1 / 0,0% (rerata 17,2%) |
| `p-resnet` (5 seed) | 0,0% semua | 3,8 / 1,7 / 0,5 / 0,1 / 1,6% (rerata **1,5%**) |
| `m-kurasi` (5 seed) | 0,0% semua | 37,9 / 61,3 / 52,4 / 80,1 / 78,9% (rerata **62,1%**) |
| `ulang00..09` (10 split) | 0,0% semua | 0,0–**86,4%** (rerata 34,5%) |
| pilot `p-lantai` / `p-petak16` / `p-petak24` / `p-gabung` | 0,0% | 7,7 / 0,0 / 0,0 / 0,0% |

Tiga hal yang mengikuti:

1. **Plafonnya tidak pernah aktif, pada 30 bobot dari 30.** Karena itu
   melebarkannya ke 14 tidak memperbaiki apa pun (Bagian 6) — dan karena itu
   analisis A5 tinjauan, yang menaksir plafonnya 7,39 **px**, gugur: ia
   membandingkan piksel kanvas dengan satuan ternormalisasi.
2. **Lantainya aktif dan sangat tidak stabil**: 0% sampai 86,4% bergantung seed
   dan split. Di bawah lantai gradiennya nol sementara inferensi memakai nilai
   mentah. Patologi yang digambarkan A5 nyata; letaknya di ujung yang
   berlawanan.
3. Lengan `plafon` **bukan intervensi bersih**: saturasi lantainya ikut bergerak
   (9,5% → 17,2%). Jangan dibaca sebagai "pengaruh plafon saja".

Lengan terkurasi adalah yang **paling tersaturasi dari semuanya** (rerata
62,1%, sampai 80,1% pada satu seed) — dan ia juga satu-satunya lengan hetero
yang ρ-nya positif. Hubungan itu dikejar di T9.

Pengukur: `scripts/saturasi_jepitan.py` → `results/saturasi-jepitan.json`,
atas 30 bobot, tidak satu pun dilewati. Pola bawaannya tetap mencari
`seed*.pt` dan `kurasi-seed*.pt` meski keduanya tidak ada, supaya ketiadaan
bobot Windows itu terlihat setiap kali skripnya dijalankan (Bagian 1).

### T3 — Rantai σ → galat landmark → galat sudut: kedua mata rantai bekerja, komposisinya yang gagal — **TEGUH**

`scripts/kontrol_rantai_terkoreksi.py --tag dasar`, rerata 5 seed, n = 50/seed,
tersimpan di `results/kontrol-rantai-terkoreksi-dasar.json`:

| Sambungan | ρ |
|---|---|
| σ(68) → galat landmark(68) — **mata rantai 1 sebenarnya** | **+0,273 ± 0,098** |
| σ(8) → galat(8) vertebra ujung | +0,221 ± 0,093 |
| σ(68) → galat(68), skala asli | +0,354 ± 0,057 |
| σ(8) → galat(8), skala asli | +0,356 ± 0,099 |
| galat(68) → galat sudut — *yang dipakai naskah lama* | +0,167 ± 0,114 |
| galat(8) → galat sudut | +0,203 ± 0,124 |
| **galat arah kemiringan → galat sudut** | **+0,546 ± 0,110** |
| **σ(8) → galat sudut — di sini putusnya** | **−0,004 ± 0,179** |

Rerata atas 68 landmark memang nyaris tautologis sebagai kontrol; diukur pada
besaran yang benar — galat arah vektor kemiringan kedua vertebra ujung
**terpilih** — sambungan kedua itu +0,546, tiga kali lebih kuat daripada yang
naskah lama laporkan. **Klaim "tidak ada ketidakpastian berbasis landmark yang
dapat memeringkat galat sudut" karena itu tidak punya dasar dan sudah dicabut.**

### T4 — Hasil null punya daya uji, dan arahnya menguatkan naskah — **TEGUH**

10 pembagian ulangan, satu model per pembagian, **315 citra uji unik**
(`results/daya-uji-null.json`):

| | Nilai |
|---|---|
| ρ gabungan (500 pengamatan) | +0,0118 |
| **CI 95% bootstrap atas citra** | **[−0,076, +0,099]** |
| SE bootstrap | 0,0445 |
| p naif — **jangan dipakai** | 0,793 |
| ρ(σ, keparahan) gabungan | −0,170 |
| ρ(galat, keparahan) gabungan | +0,180 |

Lebar selangnya 0,175, jauh lebih sempit dari taksiran tinjauan [−0,18, +0,37].
Klaimnya berubah sifat: bukan "kami gagal menemukan korelasi pada 50 citra",
melainkan **korelasi apa pun di atas 0,10 dapat disingkirkan dengan keyakinan
95% atas 315 citra independen**. Per-pembagian ρ berkisar −0,144 sampai +0,133,
semua CI Fisher-nya memuat nol.

Ini juga yang mengunci aturan baca nomor 4: n efektif adalah 50 per model, dan
250 atau 500 pasangan citra–seed bukan n independen.

### T5 — Narasi "cabang" sebagai penyebab: **GUGUR**

`frac_cabang_beda` → galat sudut: **−0,007 (p = 0,91)** utama, +0,045 (p = 0,48)
atas, +0,035 (p = 0,58) bawah, atas 250 pasangan citra–seed
(`results/kontrol-rantai-terkoreksi-dasar.json`). Tidak ada hubungan pada sudut
mana pun.

Fakta cabangnya tetap dan tetap dilaporkan, hanya sebagai **peringatan
protokol**, bukan penjelasan: `dasar` 38,4 ± 8,6% cuplikan berpindah cabang dan
46,2 ± 4,2 dari 50 citra goyah; `seed` 32,6 ± 7,3% dan 43,4 ± 4,9 (angka naskah
lama). Lengan dengan galat landmark terendah justru paling goyah
(`ensemble` 39,9%, `p-resnet` 40,6%) dan `kurasi` paling stabil (24,0%).

### T6 — Mekanisme "seri argmax" yang diusulkan tinjauan: **GUGUR**

Margin argmax = selisih antara selisih-kemiringan terbesar dan terbesar kedua.
Kalau mekanismenya benar, margin wajib meramalkan sd.

- **Pada model**: ρ(margin, sd_MC) = **−0,006 (p = 0,92)** atas 250 pasangan
  citra–seed. Tersimpan permanen di `results/mekanisme-pembalikan.json` →
  `margin_vs_sd_model`, bukan lagi hitungan sekali pakai.
- **Pada simulasi**: ρ(margin, sd) tetap kecil di semua amplitudo derau
  (+0,157 pada 10 px, −0,288 pada 40 px, −0,104 pada 80 px).
- Margin memang tumbuh terhadap keparahan (+0,233, p = 0,10), jadi bahan
  mekanismenya ada — ramalannya saja yang tidak terjadi.

Median margin 1,02° (0,02–4,07°) atas 50 citra uji.

### T7 — Pembalikan tanda itu milik geometri definisi sudut, dan bergantung amplitudo — **TEGUH untuk simulasinya**

Dua efek nyata yang saling meniadakan, atas 250 pasangan citra–seed lengan
`dasar`: sd_MC → keparahan **−0,411 (p = 1,3e−11)** sementara galat →
keparahan **+0,249 (p = 6,7e−05)**. Jadi ρ ≈ 0 bukan "tidak ada sinyal",
melainkan sinyal yang terbalik.

Diuji **tanpa model sama sekali** (`scripts/mekanisme_pembalikan.py`, 50 citra,
400 cuplikan, derau Gaussian isotropik berskala TETAP pada landmark **acuan**,
yang menurut konstruksinya tidak membawa satu bit informasi kesulitan):

| Derau | ρ(keparahan, sd) | p | sd median ringan / sedang / berat | cuplikan di plafon 90° |
|---|---|---|---|---|
| 10 px | −0,044 | 0,76 | 4,00 / 3,90 / 3,76 | 0,1% |
| 20 px | −0,231 | 0,11 | 7,70 / 7,38 / 6,18 | 1,7% |
| 30 px | −0,424 | 0,002 | 11,03 / 10,96 / 7,09 | 7,7% |
| **40 px** | **−0,749** | 4e−10 | 13,84 / 11,78 / 6,45 | 23,3% |
| 50 px | −0,622 | 1e−06 | 13,23 / 10,04 / 4,27 | 46,5% |
| 60 px | −0,344 | 0,015 | 9,26 / 7,36 / 2,96 | 69,2% |
| 80 px | −0,137 | 0,34 | 4,01 / 3,56 / 1,89 | 91,9% |

Dua kesimpulan:

1. **Definisi sudut Cobb sendiri membalik sinyal kesulitan**, tanpa model dan
   tanpa derau yang informatif. Sebabnya pengondisian arkus kosinus dekat
   kos = 1: tulang belakang nyaris lurus menempatkan hasil kali dalam di daerah
   d·arccos(x)/dx = −(1−x²)^(−1/2) yang meledak.
2. **Efeknya bergantung amplitudo, dan kurvanya tidak monoton.** Di bawah 20 px
   tidak ada pembalikan signifikan; puncaknya −0,749 pada 40 px; di atas itu
   melemah karena cuplikan menumpuk di plafon 90° (46,5% pada 50 px, 91,9% pada
   80 px) — peluruhannya artefak plafon, bukan melemahnya efek.

Karena itu keterbatasan naskah milik **rezim galat landmark**, bukan milik
definisi secara mutlak. Model ini ada di 58–61 px.

Yang **belum** mapan: bahwa sumbu-x simulasi (amplitudo derau isotropik pada
landmark acuan) sepadan dengan sumbu-x model (galat landmark terealisasi).
Lihat T9.

### T8 — Akurasinya bukan resep: tiga tuas dicoba, tidak satu pun menolong — **TEGUH**

Instruksi penulis: perbaiki dulu; kalau memang tidak bisa, turunkan klaimnya.
Keduanya dikerjakan dalam urutan itu. Semua tuas disaring satu seed; hanya yang
menggerakkan metrik dijalankan lima seed. Uji berpasangan lawan lengan `dasar`:

| Tuas | MAE gabungan | p | Galat landmark | p |
|---|---|---|---|---|
| plafon log-var 4→14 | 7,06 ± 1,02° | 0,110 | 60,98 ± 2,19 | 0,663 |
| ResNet-50 (13,4× param) | 6,85 ± 0,27° | 0,375 | **58,15 ± 1,98** | **0,005** (t = 5,60) |
| label terkurasi | 6,47 ± 0,29° | 0,680 | **44,18 ± 0,72** | **1e−04** (t = 17,97) |
| lantai −10→−20 *pilot* | 6,71° | — | 58,74 | — |
| petak 16×6 *pilot* | 7,29° | — | 63,63 | — |
| petak 24×9 *pilot* | 7,82° | — | 68,16 | — |
| petak 16×6 + lantai −20 *pilot* | 7,00° | — | 65,01 | — |

- **Kapasitas bukan kendalanya.** 13,4× parameter membeli perbaikan landmark
  **4,0%** dan **nol** perbaikan sudut (MAE utama 6,65 → 6,59°, p = 0,89).
- **Hipotesis kehalusan kepala GUGUR.** Petak lebih halus memburukkan akurasi
  secara **monoton**: 8×3 → 16×6 → 24×9 memberi 6,07 → 7,29 → 7,82° dan
  59,77 → 63,63 → 68,16 px, sambil menaikkan parameter 1,84 → 4,34 → 8,52 M.
- **Yang betul-betul menggerakkan galat landmark adalah kualitas label**
  (−27%), bukan arsitektur. Itu menunjuk ke set latih, bukan ke model.
- Kendala pengikat yang tersisa: **298 citra latih** setelah
  `PORSI_VALIDASI = 0,10` (295 dari 328 pada varian terkurasi), untuk **136
  koordinat** yang diregresi per citra.
- Untuk keluar dari rezim pembalikan (< 20 px) diperlukan pengurangan galat
  landmark kira-kira **tiga kali**, bukan 4%.

Kepala heatmap tetap **tidak dipakai untuk kesimpulan apa pun**: tidak pernah
konvergen (MAE ~50° setelah 6 epoch, peta panas nyaris seragam), didiagnosis
sebagai gradien soft-argmax yang hilang, sudah dicoba dengan supervisi entropi
silang tanpa hasil. Kodenya tetap ada, hasilnya tidak diklaim.

### T9 — Dosis galat landmark: **SEJALAN dan jauh lebih kuat setelah semuanya diulang di satu mesin**, dengan satu penjelasan saingan yang belum dapat dipisahkan

Kurva dosis T7 memberi ramalan yang dapat diuji: pada rezim 50–60 px,
**menurunkan** galat landmark seharusnya membuat pembalikan terukur **lebih
kuat**. Kemarin ramalan itu hanya punya satu titik uji (ResNet-50) dan satu
pengamatan lawan (lengan terkurasi). Sekarang ada lima lengan di satu mesin,
satu revisi kode, dan **tiga sumber ketidakpastian yang berbeda**.

| Lengan | Sumber σ | Galat landmark | ρ(σ, galat sudut utama) |
|---|---|---|---|
| `m-ensemble` | sebaran 4 anggota | **56,53 px** | **−0,219 ± 0,007** |
| `p-resnet` | kepala hetero | 58,15 ± 1,98 px | **−0,216 ± 0,077** |
| `dasar` | kepala hetero | 60,60 ± 1,53 px | −0,040 ± 0,052 |
| `plafon` | kepala hetero | 60,98 ± 2,19 px | −0,022 ± 0,047 |
| `m-dropout` | MC dropout | 62,48 ± 2,15 px | −0,034 ± 0,170 |

Peringkatnya hampir sempurna: **Spearman +0,900, n = 5 lengan**. Satu-satunya
tukar peringkat ada antara `plafon` dan `m-dropout`, yang ρ-nya berbeda 0,002 —
di bawah derau.

**Koreksi p, 4 Nov 2026.** Angka p = 0,037 yang sempat tercatat di sini adalah
p **asimtotik** `scipy.stats.spearmanr`, dan ia tidak sah pada n = 5 — persis
perangkap yang dokumen ini sudah peringatkan untuk n = 4 di bawah. p permutasi
**eksaknya**, atas seluruh 120 permutasi:

| | p |
|---|---|
| dua sisi | **0,083** (10/120) |
| satu sisi, arah diramalkan T7 lebih dulu | **0,042** (5/120) |

Pearson +0,924 (p = 0,025) tetap, tetapi ia mengandaikan kenormalan atas lima
titik dan karena itu bukan sandaran utama. Yang boleh ditulis di naskah adalah
p eksaknya, dan bila p satu sisi dipakai, naskah harus menyatakan bahwa arahnya
diramalkan simulasi T7 **sebelum** lengan-lengan ini diukur. Dengan n = 5
pilihan satu-atau-dua sisi memindahkan kesimpulan melintasi 0,05, jadi
mengutipnya tanpa menyebut yang satunya menyesatkan.

Atas 25 jalan individual anotasi asli, Spearman +0,631 (p = 0,001); p
tingkat-jalan itu optimistis karena jalan dalam satu lengan bukan undian bebas,
jadi **yang dipakai menyimpulkan adalah angka tingkat-lengan.**

Yang membuat ini lebih kuat daripada kemarin:

1. **Perancu jepitan log-varians tidak lagi menjelaskan semuanya.**
   `m-ensemble` memakai sebaran antar-anggota dan `m-dropout` memakai MC
   dropout; **keduanya tidak melewati jepitan log-var sama sekali.** Kalau
   ρ negatif hanya gejala σ yang terpotong di lantai, kedua lengan bebas-jepitan
   itu harus sama-sama negatif kuat. Yang terjadi: −0,219 dan −0,034, berbeda
   0,185, dan keduanya duduk persis di tempat yang diramalkan galat
   landmark-nya. **Jepitan gagal di uji yang dosis lolos.**
2. **Pengamatan lawan terkurasi punya penjelasan sendiri** (lihat di bawah).
3. Rentangnya kini mencakup tiga estimator, jadi efeknya bukan sifat satu
   kepala.

**Penjelasan saingan yang belum bisa dipisahkan — saturasi lantai.** Atas empat
lengan berkepala hetero, fraksi koordinat di bawah lantai log-varians (T2)
memeringkat ρ dengan **sempurna**:

| Lengan | di bawah lantai | ρ |
|---|---|---|
| `p-resnet` | 1,5% | −0,216 |
| `dasar` | 9,5% | −0,040 |
| `plafon` | 17,2% | −0,022 |
| `m-kurasi` | **62,1%** | **+0,108** |

Spearman +1,000 atas n = 4; p eksaknya 0,083 dua sisi (2/24) dan 0,042 satu
sisi, bukan angka kecil yang `scipy.stats.spearmanr` laporkan untuk n sekecil
itu — **jangan kutip p asimtotik di sini.** Perhatikan bahwa p eksak saingan
ini **sama** dengan p eksak urutan dosis (0,083 dua sisi): pada n sekecil ini
keduanya tidak terpisahkan bahkan dari segi p-nya.

Dan dua penjelasan ini **bukan variabel yang sama**: atas keempat lengan hetero
itu, saturasi lantai lawan galat landmark berkorelasi **−0,200**
(p eksak 0,917 dua sisi; angka 0,80 yang sempat tercatat adalah p asimtotik),
yakni tidak berhubungan. Jadi keduanya peramal yang hampir ortogonal, masing-
masing cocok sempurna pada himpunan yang bisa ia jangkau, dan **data yang ada
tidak dapat memisahkannya**. Yang bisa dikatakan: dosis menjelaskan kelima
lengan anotasi asli termasuk dua yang bebas jepitan; saturasi lantai
menjelaskan keempat lengan hetero termasuk pencilan terkurasi.

**Lengan terkurasi — pencilan kemarin, sekarang punya dua jalan keluar.**
Ia berulang dan malah menguat: ρ = +0,011 (Windows) → **+0,108 ± 0,081**
(mesin ini), pada 44,35 px yang menurut kurva dosis mestinya dekat puncak
pembalikan. Dua hal menjelaskannya, dan tidak perlu memilih: (a) ia
**paling tersaturasi** dari semua lengan, 62,1% koordinatnya di bawah lantai,
jadi σ-nya memang paling terpotong; dan (b) label acuannya berganti, jadi galat
landmark **dan** galat sudutnya diukur terhadap acuan yang berbeda — ia tidak
berada pada sumbu-x yang sama. Mengeluarkannya dari analisis dosis kini
beralasan, bukan kebetulan menguntungkan.

**Yang tetap harus dinyatakan sebagai batas:**

- **ρ tidak stabil lintas-mesin pada galat landmark yang sama.** Ensemble
  Windows (56,80 ± 0,32 px) memberi ρ = +0,027, ensemble mesin ini
  (56,53 px, anggota `dasar-seed1..4`) memberi −0,219. Galat landmarknya beda
  0,27 px; ρ-nya beda 0,25. Jadi ada yang bekerja selain galat landmark, dan
  besarnya setara dengan seluruh efek yang kita ukur.
- **n-nya lima lengan, bukan lima puluh.** Spearman +0,900 pada n = 5 adalah
  bukti yang menyenangkan, bukan bukti yang menutup perkara.
- Kelima baris `m-ensemble` memakai **empat anggota yang sama**; yang berubah
  hanya seed pencuplikan MC. Karena itu ±0,007 bukan sebaran pelatihan dan
  galat landmarknya ±0,00. Uji berpasangannya terhadap lengan lain **tidak
  sah**; angkanya dipakai sebagai satu titik, bukan lima.
- Lebar mentah ResNet naik, bukan turun (35,38 → 42,21), jadi σ-nya bukan versi
  mengecil dari σ `dasar`.

**Rumusan yang boleh ditulis:** urutan pembalikan atas lima lengan dengan tiga
estimator berbeda mengikuti galat landmark sebagaimana diramalkan simulasi
(Spearman +0,900; p eksak 0,083 dua sisi, 0,042 satu sisi), dan dua lengan yang
tidak memakai jepitan log-varians ikut mengikutinya — tetapi saturasi lantai
memeringkat lengan hetero sama baiknya dengan p eksak yang sama, ketidakstabilan
lintas-mesin sebesar efeknya sendiri, dan n-nya lima. **Sejalan, bukan
diputuskan.**

Pengukur: `scripts/dosis_lengan.py` → `results/dosis-lengan.json`; saturasi
lantainya dari `scripts/saturasi_jepitan.py` → `results/saturasi-jepitan.json`.

### T10 — Keterulangan antar-jalan lebih lemah dari yang naskah akui — **TEGUH**

Konfigurasi nominal yang sama, dilatih ulang pada revisi kode sekarang di mesin
lain (`seed*` → `dasar*`):

| Metrik | `seed` (Tabel I) | `dasar` (ulang) | berpasangan |
|---|---|---|---|
| MAE gabungan | 6,51 ± 0,48° | 6,59 ± 0,65° | p = 0,852 |
| **MAE utama** | **5,97 ± 0,46°** | **6,65 ± 1,16°** | p = 0,392 |
| galat landmark | 59,77 ± 2,03 px | 60,60 ± 1,53 px | p = 0,241 |
| galat kalibrasi | 0,0595 ± 0,0186 | 0,0770 ± 0,0062 | **p = 0,052** |
| ρ(σ, galat lm) per citra | 0,343 ± 0,114 | 0,273 ± 0,098 | — |
| MPIW 95% utama | 48,91 ± 5,98 | 53,98 ± 4,61 | — |

Keduanya sepakat dalam sebaran seed pada MAE, tetapi selisihnya cukup besar
sehingga **pembandingan satu seed tidak dapat memisahkan selisih di bawah
setengah derajat** — itu sebabnya tuas disaring satu seed dan disimpulkan lima.
Yang paling bergerak justru MAE utama (0,68°) dan galat kalibrasi (p = 0,052),
dua angka yang dikutip abstrak. Sudah menjadi butir batasan keterulangan di
Diskusi; **pastikan ia tidak hilang dalam perombakan.**

### T11 — ResNet-50 memperbaiki kalibrasi, dan itu belum ada di naskah — **TEGUH, belum ditulis**

Galat kalibrasi (|empiris − nominal| dirata-rata atas 10 tingkat 0,50–0,95):

| Lengan | ternormalisasi | mutlak | p lawan `dasar` (ternorm) |
|---|---|---|---|
| `dasar` | 0,0770 ± 0,0062 | 0,0730 ± 0,0084 | — |
| `p-resnet` | **0,0479 ± 0,0071** | 0,0511 ± 0,0107 | **0,004** |
| `kurasi` | 0,0601 ± 0,0078 | 0,0570 ± 0,0069 | **0,021** |
| `plafon` | 0,0687 ± 0,0230 | 0,0641 ± 0,0194 | 0,546 |
| `m-kurasi` | 0,0565 ± 0,0149 | — | 0,707 lawan `kurasi` Windows |
| `m-dropout` | 0,0627 ± 0,0165 | — | 0,750 lawan `dropout` Windows |
| `m-ensemble` | 0,0561 ± 0,0017 | — | 0,050 lawan `ensemble` Windows |
| `seed` | 0,0595 ± 0,0186 | 0,0595 ± 0,0225 | 0,052 |

Ini **temuan positif yang belum diklaim di mana pun**: dua intervensi yang
memperbaiki galat landmark juga memperbaiki kalibrasi secara signifikan,
sementara satu yang tidak memperbaiki landmark tidak memperbaiki kalibrasi.
Pertimbangkan memasukkannya ke IV-B pada perombakan — dengan catatan n = 5 dan
bahwa galat kalibrasi di sini dihitung setelah conformal, jadi yang bergerak
adalah keketatan cakupan empiris, bukan jaminan conformal-nya.

### T12 — Penyempitan interval dari label terkurasi: nyata, tetapi hanya satu dari dua skor — **TEGUH**

| Skor | Tingkat | Sudut | MPIW asli | MPIW terkurasi | Selisih |
|---|---|---|---|---|---|
| ternormalisasi | 90% | utama | 33,97 | 27,86 | **−18%** |
| ternormalisasi | 95% | utama | 48,91 | 34,71 | **−29%** |
| mutlak | 90% | utama | 26,91 | 27,14 | +1% |
| mutlak | 95% | utama | 38,54 | 34,88 | −9% |
| ternormalisasi | 95% | atas | 43,92 | 43,82 | ~0 |
| mutlak | 95% | atas | 43,36 | 46,73 | **+8%** |

Jadi "sebagian besar lebar interval ternyata kualitas label" **tidak** didukung
secara umum (A7 tinjauan dinyatakan terlalu luas). Yang didukung: kualitas
label menyempitkan interval **skor ternormalisasi pada sudut utama** secara
besar, sementara skor mutlak hampir tidak bergerak. Itu tetap membantah tesis
"lebar = geometri", tetapi hanya untuk satu dari dua skor. **Tulis versi
sempitnya.**

### T13 — Kualitas label: audit sendiri tidak sejalan dengan rating kurasi — **TEGUH**

102 dari 481 citra dirating *bad* oleh anotasi terkurasi. Audit proyek ini: 74
citra *bad* ternyata layak, 25 *medium* tidak layak. Sudut acuan karena itu
bukan besaran yang sudah mapan. Sumber: `results/contoh-kualitas/`,
`scripts/contoh_kualitas.py`, dan `docs/anomali-data.md`.

### T14 — Biaya ketidakpastian, dan konfigurasi mana yang termahal — **TEGUH**

**Koreksi 2026-11-08: ini bukan dua mesin, ini dua sistem operasi.** Keduanya
melaporkan CPU yang sama, `13th Gen Intel Core i7-13700HX` — Windows lewat
string `Intel64 Family 6 Model 191 Stepping 2`, mesin ini lewat `/proc/cpuinfo`.
Jadi sepanjang dokumen ini, "dua mesin" harus dibaca sebagai **dua lingkungan
jalan pada model CPU yang sama**, dan itu melemahkan satu hal sekaligus
menguatkan yang lain: ia **bukan** bukti keterbawaan lintas perangkat keras
(T16 karena itu lebih sempit dari yang terdengar), tetapi ia menjadikan
selisih yang terukur sebagai efek pustaka dan penguliran, bukan efek prosesor.
Yang **tidak** dapat diperiksa dari repositori: apakah GPU-nya sama, sebab
`train_hetero.py` dan `train_baseline.py` tidak mencatat medan mesin apa pun
ke JSON hasil (Bagian 7).

**Keputusan penulis 2026-11-08: tetap angka Windows di abstrak dan Kesimpulan,
dan tabel efisiensi diberi kolom kedua.** Sudah diterapkan di keempat naskah
beserta catatan kaki yang menyatakan kolom mana yang dikutip di tempat lain.

| Komponen, satu utas | Windows 10 build 26200 | Linux 7.0.0-38 (mesin ini) |
|---|---|---|
| jaringan hetero | 20,31 ± 1,51 ms | 19,11 ± 1,55 ms |
| praproses | 4,84 ms | 4,04 ms |
| perambatan MC, T = 1000 | 12,44 ms | **6,85 ms** |
| **total** | **37,59 ms** | **30,00 ms** |
| jaringan titik tunggal | 18,77 ± 0,99 ms | **26,83 ± 0,70 ms** |

Dua hal yang harus dibaca sebelum memilih:

1. Selisih totalnya hampir seluruhnya dari **perambatan** (12,44 → 6,85 ms).
   Jadi "ketidakpastian itu murah" justru lebih benar di mesin ini, bukan
   kurang.
2. **Urutan jaringan hetero lawan titik tunggal BERBALIK antar sistem
   operasi**: di Windows titik tunggal lebih cepat (18,77 lawan 20,31), di sini
   lebih lambat (26,83 lawan 19,11) — pada model CPU yang sama. Padahal cabang
   varians hanya menambah parameter kepala.

   **Koreksi atas laporan saya sendiri:** saya sempat menyebut ini
   "mengharuskan klaim *cabang varians nyaris gratis* dilepas". Setelah
   naskahnya diperiksa, klaim itu **tidak ada di naskah**. Yang ditulis RQ3
   adalah bahwa *perambatan* menambah 12,4 ms ke pipa 25,2 ms — dan itu tahan
   di kedua lingkungan, bahkan lebih kuat di sini (6,85 ms). Catatan Tabel
   efisiensi juga hanya mengklaim soal **parameter**, bukan latensi. Jadi tidak
   ada yang perlu ditarik; yang perlu ada hanyalah catatan kaki bahwa urutannya
   tidak stabil, dan itu sudah ditambahkan.

Pengukur: `scripts/banding_mesin.py`, yang juga menandai sendiri pembalikan
urutan itu. Rincian versi Windows, yang masih jadi sumber naskah:

| Komponen | Waktu |
|---|---|
| jaringan, 1 utas | 20,31 ± 1,51 ms (median 20,04; p95 22,80) |
| jaringan, 4 utas | 12,20 ± 1,41 ms |
| praproses (CLAHE, citra 2000×750) | 4,84 ms |
| perambatan MC, T = 1000 | 12,44 ms |
| **total 1 utas** | **37,59 ms** |
| titik tunggal, pembanding | 18,77 ms jaringan + 4,94 praproses |

0,912 GFLOPs (1 MAC = 2 FLOPs). Inferensi tetap **satu evaluasi jaringan**.
Perambatan dengan panggilan Python per cuplikan ~4× lebih mahal dan akan
menempatkan perambatan di atas jaringannya sendiri.

Yang termahal **bukan** ensemble: MC dropout k = 50 ≈ **1,03 s** (27×),
ensemble 4 anggota ≈ 98 ms, metode lengkap 37,6 ms. Keduanya melanggar O2
(satu evaluasi jaringan). Dua angka terakhir **diturunkan**, bukan diukur
langsung: 50 × 20,31 + 4,84 ms dan 4 × 20,31 + 4,84 + 12,44 ms. Kalau naskah
mengutipnya sebagai pengukuran, perbaiki jadi taksiran.

### T15 — Butir-butir kecil yang sudah terukur — **TEGUH**

| | Yang terukur | Sumber |
|---|---|---|
| **Tinggi vertebra** | median **88,7 px** (36,0–218,2) dari landmark acuan, jadi galat 59,8 px = **67% tinggi satu vertebra**. Tinjauan menaksir ±140 px dan 25–40% — kenyataannya lebih buruk | B12 |
| **Fraksi validasi** | `PORSI_VALIDASI = 0,10` → jaringan melihat **298 dari 331** citra latih (295 dari 328 terkurasi) | B6 |
| **Hetero lawan titik tunggal** | Windows: 6,51 lawan 7,11° **tidak signifikan** (t = 1,83, p = 0,14; Wilcoxon p = 0,19), tanda **berbalik** pada 1 dari 5 seed. **Diulang di mesin ini**: 6,59 lawan 7,45°, t = 2,55, p = 0,063, Wilcoxon p = 0,125, tanda tetap berbalik pada 1 dari 5 seed. Kesimpulannya tahan di kedua mesin: tidak signifikan, dan klaimnya tetap "tidak ada penurunan akurasi" | B10 |
| **Membuang prediksi > 75°** | ρ gabungan −0,008 (n = 243) lawan −0,001 (n = 250): hasil null **tahan** | B9 |
| **Cakupan serentak** | 0,808 ± 0,074 (90%) dan 0,904 ± 0,039 (95%) untuk skor ternormalisasi; 0,828 dan 0,896 untuk mutlak | B2 |
| **Cakupan mentah pra-conformal** | Sekarang berskrip dan diukur atas enam lengan; arahnya **tidak seragam**. Lihat T17 | B4 |
| **Simulasi penandaan** | sensitivitas 1,000 pada tingkat 95% **dengan menandai 94,8% citra** | §IV naskah |
| **Pembagian beku** | 331/100/50, sidik jari `9e578b4f30bf9f91` di `configs/split.yaml`, dibekukan sebelum eksperimen | K1 |
| **Pembagian ulangan** | 10 pembagian di `configs/split-ulang/`, tiap set uji beririsan 2–7 citra dengan pembagian beku; gabungannya **315 citra uji unik** | T4 |
| **Sudut acuan set uji** | median 37,14° (8,59–81,44°) | `mekanisme-pembalikan.json` |
| **DOI ganda** | `zhu2024metaanalysis` dan `zhu2025metaanalysis` DOI identik `10.1007/s43390-024-00954-4`; yang pertama dihapus | A11 |

### T16 — Reproduksi pada CPU yang sama di bawah sistem operasi lain: tiga dari empat keluarga lolos, `ensemble` tidak — **TEGUH, dengan lingkup yang lebih sempit daripada kedengarannya**

**Baca lingkupnya lebih dulu (koreksi 2026-11-08).** Kedua lingkungan
melaporkan model CPU yang sama (`i7-13700HX`), jadi ini **bukan** uji
keterbawaan lintas perangkat keras — ia uji keterbawaan lintas sistem operasi,
toolchain, dan revisi kode. Itu tetap uji yang berharga, dan ia memang yang
dibutuhkan untuk mengaudit Tabel I dan III, tetapi ia **tidak** menopang
pernyataan bahwa hasilnya terbawa ke perangkat keras lain. GPU-nya bahkan tidak
dapat dibandingkan, sebab skrip pelatihan tidak mencatat medan mesin apa pun
(Bagian 7).

Dijalankan 2026-11-03, 23:00–23:53, lima seed per keluarga, revisi kode
sekarang. Uji berpasangan atas seed yang sama.

| Keluarga | Metrik kunci | Windows | mesin ini | berpasangan |
|---|---|---|---|---|
| hetero asli | MAE gabungan | 6,51 ± 0,48° | 6,59 ± 0,65° | p = 0,852 |
| | galat landmark | 59,77 ± 2,03 | 60,60 ± 1,53 | p = 0,241 |
| | galat kalibrasi | 0,0595 | 0,0770 | p = 0,052 |
| **terkurasi** | MAE gabungan | 6,47 ± 0,29° | 6,45 ± 0,44° | p = 0,923 |
| | galat landmark | 44,18 ± 0,72 | 44,35 ± 0,66 | p = 0,786 |
| | ρ(σ, galat utama) | +0,011 | +0,108 | p = 0,229 |
| **titik tunggal + dropout** | MAE gabungan | 7,34 ± 0,49° | 7,33 ± 0,53° | p = 0,959 |
| | galat landmark | 64,16 ± 3,23 | 62,45 ± 2,11 | p = 0,294 |
| | ρ(σ, galat utama) | +0,044 | −0,034 | p = 0,270 |
| | MPIW95 utama | 48,96 ± 2,86 | 46,57 ± 5,82 | p = 0,200 |
| **garis dasar T3** | MAE gabungan | 7,11 ± 0,33° | 7,45 ± 0,56° | p = 0,128 |
| | galat landmark | 63,09 ± 1,01 | 63,36 ± 4,13 | p = 0,904 |
| **ensemble** | ρ(σ, galat utama) | +0,027 ± 0,062 | **−0,219 ± 0,007** | lihat catatan |
| | MPIW95 utama | 40,18 ± 1,26 | **48,98 ± 0,67** | lihat catatan |
| | galat landmark | 56,80 ± 0,32 | 56,53 | — |

**Yang lolos.** Akurasi dan galat landmark keempat keluarga pertama
mereproduksi dalam sebaran seed; tidak satu pun selisih MAE-nya mendekati
signifikan. Lengan terkurasi paling rapat (44,18 lawan 44,35 px, selisih
0,4%). Jadi Tabel I dan Tabel III **boleh dipercaya sebagai besaran**, dan
kesimpulan B10 tahan di kedua mesin.

**Yang tidak lolos.** `ensemble` tidak mereproduksi: ρ berpindah dari +0,027
ke −0,219 dan MPIW dari 40,18 ke 48,98, padahal galat landmarknya sama
(56,80 lawan 56,53 px). Sebabnya dapat ditunjuk dan bukan sekadar mesin:
ensemble Windows dibangun dari `seed1..4`, ensemble ini dari `dasar-seed1..4`,
dan σ ensemble **adalah** ketidaksepakatan antar-anggota — jadi ia mewarisi
kumpulan anggotanya seutuhnya. Keempat anggota itu bukan populasi yang sama:
σ rerata anggota Windows 1–4 berkisar 4,85–9,02 px kanvas, anggota mesin ini
8,56–13,46 px. Konsekuensinya untuk naskah: **angka
ensemble adalah sifat himpunan anggota tertentu, bukan sifat metode**, dan
baris ensemble Tabel III tidak boleh dibaca sebagai "ensemble memberi interval
tersempit" tanpa kualifikasi itu.

**Catatan n yang tidak boleh dilewatkan.** Kelima baris tiap ensemble memakai
empat anggota yang **sama**; yang berbeda hanya seed pencuplikan MC. Karena itu
±0,007 bukan sebaran pelatihan, dan uji berpasangan atas lima baris itu
melaporkan p yang jauh terlalu kecil. Angka ensemble dipakai sebagai **satu**
titik.

**Waktu pelatihan.** 283 ± 51 s per jalan hetero di mesin ini lawan
346 ± 76 s di Windows (p = 0,30), 398 ± 65 s lawan 436 ± 67 s untuk terkurasi.
Mesin ini sedikit lebih cepat, tidak signifikan.

**Apa arti "mereproduksi" di sini.** Bahwa selisihnya tidak terpisahkan dari
sebaran lima seed — bukan bahwa angkanya sama, dan **bukan** bukti bahwa tidak
ada selisih. Dengan n = 5 dayanya kecil, jadi p yang besar adalah ketiadaan
bukti selisih. Itulah sebabnya kesimpulannya dinyatakan sebagai "Tabel I dan
III boleh dipercaya sebagai besaran", bukan sebagai "angkanya tepat".

Pengukur: `scripts/banding_mesin.py` → `results/banding-mesin.json`, yang juga
menghitung ulang B10 di kedua mesin dan membandingkan latensinya.

### T17 — Cakupan mentah pra-conformal: arah biasnya **bergantung lengan**, dan naskah menyatakannya sebagai sifat metode — **TEGUH, dan menuntut perubahan naskah**

Section Metode menolak menyimpulkan arah bias kovarians diagonal dari tanda
korelasi, dan mengukurnya saja — itu keputusan yang benar (B4). Tetapi ia
mengukurnya pada **satu** lengan dan menuliskan hasilnya sebagai sifat metode:
"the propagated spread is *too narrow*, not conservative". Setelah angkanya
dijadikan berskrip dan diukur atas keenam lengan mesin ini, pernyataan itu
tidak bertahan sebagai sifat metode.

Interval Gauss **±z·û_m** di sekitar dugaan titik — bentuk yang persis dikutip
naskah — pada **sudut utama**:

| Lengan | nominal 0,90 | nominal 0,95 | arah |
|---|---|---|---|
| `m-ensemble` | **0,944** | 0,960 | **terlalu lebar** pada 0,90 |
| `p-resnet` | 0,920 | 0,940 | di sekitar nominal, tidak satu arah |
| `dasar` | 0,876 | 0,912 | terlalu sempit |
| `plafon` | 0,848 | 0,896 | terlalu sempit |
| `m-dropout` | **0,660** | 0,748 | **jauh** terlalu sempit |
| `m-kurasi` | **0,664** | 0,752 | **jauh** terlalu sempit |

Yang baik: lengan `dasar` — lengan yang angkanya dikutip naskah —
**mereproduksi**. Windows melaporkan 0,836 / 0,892; mesin ini memberi
0,876 / 0,912 pada seed yang berbeda-beda, arah sama dan besaran dekat. Jadi
angka naskahnya sendiri tidak salah.

Yang harus diubah: ia **bukan** sifat metode. Pada `m-ensemble` sebaran mentah
justru terlalu **lebar** di tingkat 0,90, dan pada `p-resnet` ia praktis
nominal. Rentangnya 0,664 sampai 0,944 — lebih lebar daripada jarak ke nominal
itu sendiri. Rumusan yang tahan: *pada konfigurasi yang dilaporkan*, sebaran
yang dirambatkan terlalu sempit, dan karena itu langkah conformal diperlukan
dan bukan kosmetik. Rumusan yang tidak tahan: bahwa perambatan diagonal
**selalu** menghasilkan interval yang terlalu sempit.

**Temuan kedua, dan ia mekanistik.** Interval kuantil empiris atas cuplikan MC
berperilaku sangat lain dari interval Gauss, dan **hanya pada sudut utama**:

| Lengan | sudut utama, z 0,90 | sudut utama, kuantil 0,90 | sudut 2–3, kuantil 0,90 |
|---|---|---|---|
| `m-ensemble` | 0,944 | **0,284** | 0,960 / 1,000 |
| `p-resnet` | 0,920 | **0,376** | 0,912 / 1,000 |
| `dasar` | 0,876 | **0,424** | 0,924 / 0,964 |
| `plafon` | 0,848 | **0,432** | 0,892 / 0,960 |

Kuantil tengah jauh lebih rapat daripada ±z·û_m padahal keduanya dihitung dari
cuplikan yang sama. Itu berarti û_m sudut utama **digelembungkan oleh ekor**:
sebarannya berekor berat dan bimodal, jadi simpangan bakunya melebih-lebihkan
lebar massa tengahnya. Dan itu terjadi **hanya** pada sudut utama, yakni
satu-satunya sudut yang ditentukan sebagai maksimum atas 17×17 pasangan — jadi
ia sejalan dengan pelompatan cabang yang naskah sendiri sebut sebagai alasan
memilih T = 1000. Sudut kedua dan ketiga, yang dipilih dengan ambang keras,
tidak memperlihatkannya.

Konsekuensi yang perlu kehati-hatian: justifikasi naskah bersandar pada bentuk
interval ±z. Bentuk itu sah sebagai yang dilaporkan, tetapi angkanya
**sensitif terhadap pilihan bentuk** — 0,876 lawan 0,424 pada lengan yang sama
— sehingga "kami mengukurnya" harus menyebutkan bentuk mana yang diukur. Itu
yang sekarang tercatat di JSON dengan dua nama terpisah dan tidak dapat
dipertukarkan.

**Yang tidak boleh disimpulkan.** Cakupan mentah yang rendah mengukur bahwa
sebaran rambatan terlalu sempit; ia **tidak** memisahkan sebabnya. Kovarians
diagonal, jepitan log-varians di lantai (T2 — perhatikan bahwa dua lengan
tersempit di sini, `m-kurasi` 62,1% dan `m-dropout` yang tanpa kepala
log-varians, bukan pasangan yang rapi), dan σ yang kurang terkalibrasi sejak
kepala dapat menyebabkannya bersama-sama. Naskah tidak boleh menyebut satu
pun di antaranya sebagai sebab.

Pengukur: `scripts/cakupan_mentah.py` → `results/cakupan-mentah.json`, dari
medan `mc.picp_z_mentah_*` dan `mc.picp_kuantil_mentah_*` yang
`eval_uncertainty.py` tulis sejak 4 Nov 2026.

### T18 — Eval MC dropout tidak dapat diulang, dan itu menyembunyikan satu "selisih signifikan" yang tidak ada — **TEGUH, sudah diperbaiki**

Ditemukan tanpa dicari: setelah menambahkan medan cakupan mentah,
`m-dropout` adalah **satu-satunya** dari enam lengan yang berkasnya berubah
nilainya, bukan hanya bertambah medan. Lima lengan lain bit-identik.

Sebabnya satu baris yang tidak ada. `scripts/train_hetero.py` membenihi RNG
torch (`torch.manual_seed`); `scripts/eval_uncertainty.py` **tidak**. MC
dropout menarik 50 jalan stokastik lewat RNG global torch, jadi dua jalan eval
yang perintahnya identik — bobot sama, seed sama, k sama — memberi angka yang
berbeda. Lengan hetero dan ensemble tidak terpengaruh karena keduanya tidak
menarik dari RNG torch saat eval.

Besarnya pergeseran antar dua jalan yang seharusnya identik, atas lima seed:

| Besaran | jalan A | jalan B | maks ⎮selisih⎮ |
|---|---|---|---|
| ρ(σ, galat utama) | −0,024 ± 0,175 | −0,036 ± 0,132 | **0,076** |
| MPIW 95% utama | 44,49 ± 4,63 | 45,64 ± 5,77 | **5,00** |
| galat landmark px | 62,57 | 62,47 | 0,40 |
| MAE gabungan | 7,314 | 7,297 | 0,127 |
| galat kalibrasi | 0,0627 | 0,0610 | 0,0113 |

**Mengapa ini penting dan bukan sekadar kebersihan.** Pergeseran ρ sebesar
0,076 itu **lebih besar** daripada jarak antara `dasar` (−0,040) dan `plafon`
(−0,022) di T9. Jadi kalau lengan dropout dipakai menyimpulkan apa pun yang
sehalus itu, derau pencuplikan evalnya saja sudah sebesar efeknya. Dan ±0,175
yang dilaporkan sebagai "sebaran seed" untuk lengan dropout sebenarnya
**mencampur** sebaran benih pelatihan dengan derau pencuplikan eval, tanpa cara
memisahkannya.

**Satu klaim gugur karenanya.** T16 sempat mencatat bahwa MPIW95 lengan dropout
berbeda signifikan antara Windows dan mesin ini (48,96 lawan 44,49, p = 0,006)
— satu-satunya selisih signifikan di seluruh tabel reproduksi. Setelah RNG
dibenihi, angkanya 46,57 ± 5,82 dan **p = 0,200**. Selisih "signifikan" itu
adalah artefak eval tak berbenih, bukan selisih antar mesin. Tabel T16
sekarang **sepenuhnya** tanpa selisih signifikan untuk ketiga keluarga yang
mereproduksi.

**Perbaikannya.** `torch.manual_seed(a.seed)` di awal `main()`
`eval_uncertainty.py`, dengan komentar yang menjelaskan mengapa ia ada di sana.
Diverifikasi: menjalankan `m-dropout-seed0` dua kali sesudahnya memberi berkas
yang **bit-identik**. Kelima seed lengan dropout dibangkitkan ulang dengan
benih itu, dan semua angka dropout di dokumen ini berasal dari jalan berbenih.

**Yang belum dapat dikatakan.** Lengan `dropout` Windows tetap keluaran eval
tak berbenih, dan bobotnya tidak ada, jadi ia tidak dapat dibangkitkan ulang
dengan benih. Angka dropout Windows di Tabel III karena itu memikul derau yang
sama, dan satu-satunya yang dapat dinyatakan tentangnya adalah bahwa ia
mereproduksi **dalam** derau tersebut.

### T19 — Pembalikan sinyal kesulitan itu kejenuhan rentang [0°, 90°], dan geometri definisi sudut bertanda **berlawanan** dengan klaim naskah — **TEGUH, dan menuntut penulisan ulang IV-E**

**Sumber:** `scripts/tinjauan-kebaruan/uji_skala_derau.py` dan
`uji_kekukuhan.py`, 15 Nov 2026, seed 20261115, 50 citra uji, sudut dihitung
lewat `cobb_angles_batch` yang sebenarnya. Catatan penuh di
`tinjauan-kebaruan-2026-11-09.md` Bagian 11.

Rancangan derau `mekanisme_pembalikan.py` memakai sd **px tetap**, padahal
panjang endplate citra uji berkisar 76–212 px dan ρ(panjang endplate, skala
citra) = +0,577. Jadi derau 40 px berarti sudut yang berbeda di tiap citra.
Rancangan **B** di bawah menyetarakan derau sudut per vertebra
(sd = k·L_i/median L), dan hanya B yang bebas perancu itu. Titik kerjanya
k = 56–62 px, yakni galat landmark kelima lengan `tab:dose-arms`.

| Rancangan B | ρ(sudut acuan, sd) kode resmi | ρ sudut tak terlipat | saturasi ≥ 89° |
|---|---|---|---|
| k = 20 px | +0,217, CI [−0,092, +0,514] | **+0,377**, p = 0,007, CI [+0,096, +0,623] | median 0,0% |
| k = 30 px | −0,331, p = 0,019 | **+0,348**, p = 0,013, CI [+0,064, +0,595] | median 0,9% |
| k = 56 px | **−0,928**, CI [−0,968, −0,833] | −0,238, p = 0,097, CI [−0,522, +0,088] | median 57,9% |
| k = 60 px | **−0,903**, CI [−0,951, −0,797] | −0,237, p = 0,097, CI [−0,513, +0,068] | median 68,4% |

Empat hal yang dapat dinyatakan:

1. **Jepitan `np.clip(dot/mod, 0, 1)` di `cobb_batch.py:92` membalik tandanya
   sendiri.** Pada k = 30 px, citra dan cuplikan yang sama memberi −0,331 lewat
   rumus resmi dan **+0,348** lewat sudut tak terlipat. Pada subset 37 citra
   dengan saturasi < 5%, ρ rumus resmi tinggal −0,122 (p = 0,471).
2. **Dua ujung, bukan satu.** k = 56 px: sd sudut utama **11,86°** untuk
   sepuluh citra terlurus lawan **5,42°** untuk sepuluh terberat, sementara
   versi tak terlipat mendatar (32,69 lawan 30,26). Plafon 90° menekan varians
   kurva berat; lipatan `|cos|` di 0 menaikkan varians tulang belakang lurus —
   yang lurus sempurna terukur **3,58°** pada derau 1°/vertebra.
3. **Geometrinya bertanda positif.** Bebas perancu dan sebelum batas
   tersentuh, ρ = **+0,402** (p = 0,0038): kurva berat punya varians sudut
   lebih **besar**. Klaim IV-E bahwa definisi sudut membalik sinyal kesulitan
   salah pada mekanismenya **dan** pada tanda efek dasarnya.
4. **Sisa efek geometris tidak terdeteksi:** −0,238 (p = 0,097, CI [−0,522,
   +0,088]). Terbuka, bukan nol.

**Yang membatalkan temuan lama.** Mekanisme arcus kosinus di IV-E
(`04-results.tex:415-417` dan kembarannya) **salah** — divergensi
d arccos(x)/dx dibatalkan dx/dθ = −sin θ, sd terukur datar 0,81° untuk
θ = 2°–80°. Dan ramalan dosisnya **berbalik**: menurunkan galat landmark
melemahkan pembalikan, lalu membalik tandanya menjadi positif.
`tab:dose-arms` karena itu bukti tentang **kejenuhan formula evaluasi**, bukan
tentang rezim galat landmark.

**Yang TIDAK tersentuh.** Tidak ada angka hasil yang berubah: MAE, cakupan,
galat kalibrasi, ρ(σ, galat) per lengan, CI [−0,076, +0,099] atas 315 citra,
dan dekomposisi rantai T3 semuanya berdiri. Yang berubah adalah **penjelasan**
atas pembalikan, bukan pengukurannya.

**Peringatan tafsir.** Pada titik kerja 56–62 px **setiap** citra tersaturasi
(40,9%–95,3% cuplikan), dan kolom tak terlipat di sana punya sd 30–36°, jadi
ia bukan sudut Cobb lagi. Perbandingan yang menanggung kesimpulan adalah
k = 20–30 px, tempat kedua kolom masih mengukur sudut.

---

---

## 5. Yang **tidak** mapan — jangan diklaim

1. **Bahwa memperbaiki galat landmark memperkuat pembalikan — sebagai
   sebab.** Setelah semuanya diulang di satu mesin, buktinya jauh lebih baik
   (Spearman +0,900 atas lima lengan, p eksak 0,083 dua sisi / 0,042 satu sisi,
   tiga estimator berbeda, dua di antaranya tanpa jepitan log-varians), tetapi
   saturasi lantai memeringkat
   lengan hetero sama baiknya dan tidak berkorelasi dengan galat landmark
   (−0,200), sementara ρ bergerak 0,25 antar mesin pada galat landmark yang
   sama. **Sejalan, bukan diputuskan** — lihat T9.
2. **Bahwa sumbu-x simulasi sepadan dengan galat landmark model.** Derau
   isotropik berskala tetap pada landmark acuan bukan galat model yang
   terkorelasi dan terstruktur. Kurvanya menunjukkan ada rezim; ia tidak
   mengkalibrasi batasnya pada skala model.
3. **Bahwa angka ensemble adalah sifat metode.** Ia sifat himpunan empat
   anggota tertentu: himpunan anggota yang berbeda memberi ρ +0,027 lawan
   −0,219 dan MPIW 40,18 lawan 48,98 pada galat landmark yang sama (T16).
4. **Bahwa perambatan diagonal selalu memberi interval terlalu sempit.**
   Benar pada lengan yang dilaporkan, tetapi `m-ensemble` justru terlalu lebar
   pada tingkat 0,90 dan `p-resnet` praktis nominal (T17). Yang boleh diklaim
   dibatasi pada konfigurasi yang dilaporkan.
5. **Bahwa cakupan mentah yang rendah menunjuk kovarians diagonal sebagai
   sebabnya.** Ia mengukur akibatnya, bukan sebabnya; jepitan lantai dan σ
   yang kurang terkalibrasi sejak kepala dapat menyumbang bersama-sama (T17).
6. **Arah bias kovarians diagonal.** Perambatan memperlakukan koordinat sebagai
   independen; galat landmark bertetangga jelas berkorelasi. Karena sudut Cobb
   adalah **selisih** dua arah kemiringan, galat sudut berkorelasi dapat
   melebarkan maupun menyempitkan. Yang teramati hanya bahwa sebaran mentah
   **menyempit berlebihan pada konfigurasi yang dilaporkan** — dan T17
   menunjukkan bahwa bahkan pengamatan itu tidak berlaku di semua lengan.
   Metode dan Diskusi akhirnya sepakat menolak membantah arahnya — **jangan
   dikembalikan ke "cenderung optimistis"**.
7. **Validitas klinis, generalisasi, perbandingan lintas-split.** Satu sumber
   data, 50 citra uji, tanpa klinisi, cakupan marginal bukan kondisional.
8. **Apa pun dari kepala heatmap.** Tidak konvergen; tidak diklaim.
9. **Bahwa hasil null berlaku untuk model landmark berakurasi sewenang-wenang.**
   Ia berlaku **pada rezim galat landmark 58–61 px**, dan batas rezimnya
   (< 20 px) berasal dari simulasi, bukan dari model terlatih.
10. **Angka Zhu yang masih dibungkus `\needsfulltext`**: heterogenitas 94%,
   subkelompok segmentasi 2,40°, subkelompok landmark 3,31°. Artikelnya belum
   terbuka (PMC memberi reCAPTCHA, Springer mengalihkan ke login). Yang sudah
   diverifikasi daring dan boleh berdiri: 50 studi, 17 studi meta-analisis,
   enam basis data sampai September 2023, CMAE gabungan 2,99°.

---

## 6. Konsekuensi untuk perombakan naskah

Daftar kerja, bukan daftar temuan. Diurut menurut risiko kalau terlewat.

**Pembaruan 9 Nov 2026 sore — penanda jadi sorotan kuning.** `\baru{...}`
kini `\hl` dari paket soul (warna `kuningbaru`) dan `\barutanda` kini chip
`BARU` berlatar kuning; seluruh paragraf yang lahir dari eksperimen ini ikut
disorot, bukan hanya penandanya. soul tidak menerima `\ref` dan `\cite` di
dalam `\hl`, jadi keduanya dibungkus `\mbox{...}`. Rinciannya di
`perubahan-naskah-2026-11-09.md`, bagian "Putaran kedua".

**Keadaan perombakan, 9 Nov 2026 — SELESAI di kedua bahasa.** Seluruh butir
"harus ditambahkan" dan "harus diperbarui" di bawah sudah masuk ke keempat
berkas yang terkena, **versi Indonesia dan versi Inggris**
(`02-metode`/`02-method`, `03-data-dan-protokol`/`03-data-and-protocol`,
`04-hasil`/`04-results`, `05-diskusi`/`05-discussion`, disalin ke
`paper-access/sections-id/` dan `paper-access/sections/`):

| Butir | Di mana sekarang |
|---|---|
| Urutan dosis lima lengan (T9) | `04-hasil` §geometri, menggantikan paragraf "Sebuah ramalan, dan ujinya"; tabel baru `tab:dosis-lengan` |
| Penjelasan saingan saturasi lantai (T9) | paragraf tersendiri sesudahnya, plus angka per lengan (T2) di §kapasitas |
| Ketidakstabilan lintas lingkungan (T16) | paragraf "Batas yang harus dinyatakan bersamanya" di §geometri, dan butir batasan di `05-diskusi` |
| Kualifikasi baris ensemble (T16) | keterangan `tab:cakupan` |
| T11, kalibrasi membaik | `04-hasil` §kapasitas, satu paragraf |
| Angka saturasi lantai per lengan (T2) | `04-hasil` §kapasitas, satu paragraf |
| Pembatasan klaim cakupan mentah (T17) | `02-metode` §perambatan dan butir kovarians diagonal di `05-diskusi` |
| Ekor berat sudut utama (T17) | `02-metode` §perambatan, sebagai pengamatan |
| Catatan keterulangan eval (T18) | `03-data-dan-protokol` §Protokol dan butir batasan baru di `05-diskusi` |
| T10 naik jadi empat keluarga | butir batasan keterulangan di `05-diskusi`, ditulis ulang |

Versi Indonesia dikerjakan lebih dulu atas permintaan penulis, dan sementara
itu `check_sejalan.py` gagal pada enam hal (64 lolos, 6 beda). Setelah versi
Inggris menyusul ia kembali **70 lolos, 0 beda**, dan keempat naskah kompilasi
bersih tanpa kotak kelebihan lebar — termasuk dalam **mode final**, yang diuji
dengan menyalakan `\draftfalse` sementara.

**Penanda perubahan.** Dua perintah baru di preamble menandai apa yang berubah
karena eksperimen 1–9 Nov 2026: `\baru{...}` mewarnai teks (teal) dan
`\barutanda` mencetak penanda ``[baru]'' di awal paragraf, judul paragraf,
butir daftar, atau keterangan tabel yang baru. Dalam **mode final keduanya
tidak mencetak apa pun**, jadi berbeda dari `\todo` dan `\needsfulltext` ia
**tidak** menggagalkan submisi; ia hanya hilang. Panggilannya boleh dihapus
kapan saja setelah penulis selesai membaca selisihnya.

**Harus dipertahankan — jangan hilang dalam perombakan:**

- Butir batasan keterulangan (T10). Ia satu-satunya tempat naskah mengakui
  bahwa Tabel I tidak dapat diaudit di mesin sekarang.
- Rumusan "consistent with the account rather than decisive for it" pada T9.
- Penolakan membantah arah bias kovarians diagonal (§5 butir 3), di **kedua**
  Metode dan Diskusi.
- Pembatasan sempit T12 pada penyempitan interval label terkurasi.
- Dokumentasi jepitan log-varians di Section II — sebelumnya naskah melaporkan
  eksperimen atas batas yang tidak pernah ia jelaskan.
- Keterangan `fig:branch` yang menyebut ρ = −0,007, supaya gambarnya tidak
  terbaca sebagai bukti sebab-akibat.

**Harus ditambahkan:**

- **Urutan dosis lima lengan** (T9): Spearman +0,900, p eksak 0,083 dua sisi
  dan 0,042 satu sisi (**bukan** 0,037; itu p asimtotik yang tidak sah pada
  n = 5), dengan tiga
  estimator dan dua di antaranya tanpa jepitan log-varians. Ini jauh lebih kuat
  daripada "satu lengan ResNet" yang naskah sekarang bersandar padanya, dan ia
  menggantikan paragraf uji-ramalan yang ada sekarang.
- **Penjelasan saingan saturasi lantai** (T9), termasuk bahwa ia tidak
  berkorelasi dengan galat landmark (−0,200) sehingga keduanya tidak dapat
  dipisahkan dengan data ini. Kalau hanya satu yang ditulis, naskah mengaku
  lebih tahu daripada datanya.
- **Ketidakstabilan lintas-mesin** (T16): ρ bergerak 0,25 pada galat landmark
  yang sama. Ini batas yang paling mudah diserang kalau tidak kita sebut
  sendiri.
- **Kualifikasi baris ensemble** Tabel III: angkanya sifat himpunan anggota,
  bukan sifat metode.
- Pertimbangkan T11 (kalibrasi membaik bersama galat landmark) sebagai temuan
  positif kecil di IV-B.
- Angka saturasi lantai per lengan (T2) — sekarang wajib, bukan opsional,
  karena T9 bersandar padanya.

- **Pembatasan klaim cakupan mentah** (T17): dari "sebaran yang dirambatkan
  terlalu sempit" menjadi "pada konfigurasi yang dilaporkan, terlalu sempit".
  Satu frasa, dan ia menutup celah yang mudah diserang: peninjau yang mengukur
  lengan ensemble akan mendapat arah yang berlawanan.
- **Catatan keterulangan eval** (T18) di bagian keterbatasan atau reproduksi:
  benih eval kini ditetapkan, dan lengan MC dropout sebelum perbaikan memikul
  derau pencuplikan sebesar 0,076 pada ρ. Ini memperkuat naskah — ia
  menunjukkan pemeriksaan yang benar-benar dilakukan.
- **Ekor berat sudut utama** (T17): û_m sudut utama digelembungkan ekor, dan
  itu terjadi hanya pada sudut yang ditentukan maksimum atas 17×17 pasangan.
  Ini menguatkan alasan naskah memilih T = 1000, dan sebaiknya ditulis di
  Metode sebagai pengamatan, bukan di Diskusi sebagai batasan.

**Harus diperbarui:**

- Butir batasan keterulangan (T10) kini bisa jauh lebih kuat: bukan lagi "satu
  konfigurasi dilatih ulang", melainkan **empat keluarga diulang di satu mesin,
  tiga mereproduksi dalam sebaran seed dan satu tidak**, dengan sebab yang
  dapat ditunjuk. Itu memperkuat naskah, bukan melemahkannya.
- Pilihan latensi (T14): 37,59 ms Windows lawan 30,00 ms mesin ini. **Keputusan
  penulis.** Kalau yang Linux dipakai, abstrak dan Kesimpulan di empat naskah
  ikut berubah, dan klaim "cabang varians nyaris gratis" harus dilepas karena
  urutannya berbalik antar mesin.

**Harus tetap tercabut:**

- "no landmark-based uncertainty can rank angle error" (T3).
- Narasi cabang sebagai **sebab** (T5); fakta cabangnya tetap, sebagai
  peringatan protokol.
- Mekanisme seri argmax (T6).
- Kata "struktural" tanpa kualifikasi rezim (T7, T8).

**Perlu diputuskan penulis:**

- Judul dan pembingkaian (B8) — menyentuh judul, abstrak, dan kesimpulan
  sekaligus.
- Afiliasi `FT-EIC`, disalin apa adanya dari naskah PQC penulis sendiri.
- 17 entri bib tak terkutip dari 23.
- `\todo{pembimbing dan pendanaan}`.
- Urutan penanda: selesaikan `\todo` dan tiga `\needsfulltext`, baru
  `\draftfalse`, tepat sebelum kirim. `\drafttrue` sekarang adalah mekanisme
  pengamannya, bukan kelalaian.

---

## 7. Utang perkakas

Keadaan 4 Nov 2026: **keempat butir lunas.** Angka yang menopang klaim tidak
lagi berasal dari skrip sekali pakai di scratchpad. Melunasinya menemukan dua
hal yang mengubah naskah, bukan hanya memindahkan kode: koreksi p di T9 dan
temuan baru T17.

| Butir | Dipakai di | Keadaan |
|---|---|---|
| Fraksi saturasi jepitan log-varians per bobot | T2, T9 | **Lunas** — `scripts/saturasi_jepitan.py` → `results/saturasi-jepitan.json` (30 bobot, tidak satu pun dilewati) |
| Urutan dosis tingkat-lengan dan saingannya | T9 | **Lunas** — `scripts/dosis_lengan.py` → `results/dosis-lengan.json` |
| Pembandingan Windows lawan mesin ini, B10, latensi | T14, T15, T16 | **Lunas** — `scripts/banding_mesin.py` → `results/banding-mesin.json` |
| Cakupan mentah pra-conformal | T15, T17, batasan kovarians diagonal | **Lunas** — `eval_uncertainty.py` menulis empat medan (`mc.picp_z_mentah_*` dan `mc.picp_kuantil_mentah_*` beserta cakupan serentaknya), keenam lengan mesin ini sudah dievaluasi ulang, dan `scripts/cakupan_mentah.py` → `results/cakupan-mentah.json` merangkumnya per lengan per sudut. Lengan `dasar` mereproduksi angka Windows (0,876 / 0,912 lawan 0,836 / 0,892); lengan lain **tidak searah**, lihat T17 |

**Utang baru, ditemukan 2026-11-08:** `train_hetero.py` dan
`train_baseline.py` tidak mencatat medan mesin apa pun ke JSON hasil — tidak
CPU, tidak GPU, tidak sistem operasi, tidak versi torch. Karena itu T16 tidak
dapat menyatakan apakah GPU kedua lingkungan sama, dan ketidakpastian itu
permanen untuk jalan Windows yang bobotnya sudah hilang. `src/eval/efisiensi.py`
sudah menulis medan `mesin`; skrip pelatihan sebaiknya menulis yang sama, dan
itu **belum** dikerjakan karena menyentuh skrip pelatihan dan hanya berdampak
pada jalan berikutnya.

Empat hal yang dicatat sambil melunasi, dan semuanya berakibat pada naskah:

1. **p asimtotik `scipy` tidak sah pada n kecil, dan saya sempat
   terjebak.** `spearman_eksak` di `dosis_lengan.py` kini menghitung p
   permutasi eksak untuk n ≤ 8 dan mencetak dua sisi maupun satu sisi. Lihat
   koreksi di T9.
2. **Eval hetero dan ensemble deterministik, eval dropout tidak — dan itu
   ketahuan justru karena diperiksa.** Lima dari enam lengan lahir ulang
   bit-identik; `m-dropout` tidak, dan sebabnya satu `torch.manual_seed` yang
   tidak ada. Lihat T18. Kalau saya hanya mengandaikan determinisme, cacat itu
   lolos dan satu selisih palsu yang signifikan tetap tercatat di T16.
3. **Satu angka naskah ternyata dua besaran.** Section Metode mengutip
   cakupan interval **Gauss ±z·û_m**, sementara yang mula-mula saya hitung
   adalah kuantil empiris MC. Keduanya menjawab pertanyaan yang sama secara
   kasar tetapi angkanya berbeda jauh pada sudut utama (0,876 lawan 0,424 pada
   lengan yang sama), jadi JSON mencatat keduanya dengan nama terpisah dan
   komentar yang melarang mempertukarkannya. Lihat T17.
4. **Bobot Windows benar-benar tidak ada.** `saturasi_jepitan.py` mencari
   `results/t4/seed*.pt` dan `kurasi-seed*.pt` dalam pola bawaannya dan tidak
   menemukan satu pun; yang terbaca hanya `dasar`, `plafon`, `p-resnet`,
   `m-kurasi`, dan sepuluh `ulang*`. Pola itu dibiarkan di sana justru supaya
   ketiadaan tersebut terlihat setiap kali skripnya dijalankan.

Sisanya sudah berskrip: `kontrol_rantai_terkoreksi.py`, `mekanisme_pembalikan.py`,
`daya_uji_null.py`, `ringkas_hasil.py`, `tabel_naskah.py`, `severity_bins.py`,
dan enam pemeriksa `check_*.py`.
