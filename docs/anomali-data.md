# Daftar anomali data — dengan path lengkap

Seluruh berkas di bawah **sudah diperiksa keberadaannya** pada 2026-09-07.
Angka dan daftar ini dapat diulang dengan `python scripts/explore_data.py`
(bagian d dan e).

Path ditulis relatif terhadap akar repo `C:\Users\ridho\project\skoliosis`.

Ringkasan:

| # | Anomali | Jumlah | Dampak |
|---|---|---|---|
| 1 | Sudut hitungan tidak cocok GT (cabang ambang) | 11 citra | Sudut ke-3 bisa meleset puluhan derajat |
| 2 | Sudut GT mustahil (>90°) | 3 citra | GT tidak dapat dipercaya |
| 3 | Vertebra < 17 pada anotasi terkurasi | 3 citra | **Bukan data rusak** — koreksi yang benar tapi tak muat di format tetap. Kotak terbawah yang dibuang, pada ketiganya |
| 4 | Citra Spinal-AI2024 tanpa baris GT | 1 citra | Loader indeks menggeser seluruh label |
| 5 | XML uji tanpa baris penilaian kualitas | 1 berkas | Penilaian kualitas tidak lengkap |

**Ketiga golongan ini berbeda sifat, jangan disamakan.** Anomali 1 adalah
ketidaksepakatan definisi; anomali 2 adalah ground truth yang memang salah;
anomali 3 **bukan kerusakan data sama sekali** — justru koreksi yang lebih benar
daripada anotasi aslinya, yang kebetulan melanggar asumsi bentuk tetap.
"Anomali" di sini berarti "menyimpang dari asumsi format", bukan "cacat".

**Anomali 1 dan 2 tidak beririsan sebagian — mereka saling melengkapi.** Ada 14
citra yang perhitungan sudutnya berselisih >1° dari GT. Sebelas di antaranya
terjelaskan oleh ambang cabang (anomali 1); **tiga sisanya persis ketiga citra
ber-GT mustahil** (anomali 2). Jadi tidak ada sisa yang tidak terjelaskan.

---

## Anomali 1 — selisih sudut akibat ambang cabang (11 citra)

Semua cocok **persis (≤ 0,02°)** dengan cabang logika `S-bawah`, sedangkan
implementasi memilih cabang lain. Rasio ambangnya berdempetan di 0,92–1,19
(ambang = 1,0). Lihat `kb-skoliosis-cobb-angle.md` Sec. 3.1.

Kolom "Kordon" adalah penilaian kualitas anotasi. Perhatikan **7 dari 11 dinilai
"good"** — ini bukan persoalan anotasi buruk, melainkan definisi sudut.

| Galat | Kordon | Rasio | Baris | Citra (`data/aasce/extracted/train/`) |
|---|---|---|---|---|
| 40,66° | good | 0,923 | 344 | `sunhl-1th-24-Jul-2016-28 B AP.jpg` |
| 21,18° | bad | 0,943 | 120 | `sunhl-1th-10-Jan-2017-235 D AP.jpg` |
| 20,32° | medium | 0,952 | 165 | `sunhl-1th-10-Jan-2017-254 C AP.jpg` |
| 17,71° | good | 0,966 | 166 | `sunhl-1th-10-Jan-2017-254 D AP.jpg` |
| 15,48° | good | 0,991 | 168 | `sunhl-1th-11-Jan-2017-254 F AP.jpg` |
| 12,94° | good | 0,992 | 169 | `sunhl-1th-11-Jan-2017-254 G AP.jpg` |
| 12,74° | good | 0,986 | 467 | `sunhl-1th-26-Jul-2016-90 A AP.jpg` |
| 7,53° | good | 1,193 | 263 | `sunhl-1th-20-Jul-2016-coronal3.jpg` |
| 5,24° | medium | 0,985 | 119 | `sunhl-1th-10-Jan-2017-234 B AP.jpg` |
| 3,50° | good | 0,982 | 284 | `sunhl-1th-21-Jul-2016-27 A AP.jpg` |
| 3,06° | good | 0,942 | 54 | `sunhl-1th-09-Jan-2017-197 D AP.jpg` |

Kolom "Baris" adalah nomor baris pada `data/aasce/extracted/train_txt/angles.csv`,
`landmarks.csv`, dan `filenames.csv` (ketiganya sejajar, 1-indeks).

Anotasi terkurasi tiap citra ada di
`data/zenodo-curated/ann_train/<nama>.xml` (nama sama, ekstensi `.xml`).

---

## Anomali 2 — sudut ground truth mustahil (3 citra)

Kode evaluasi resmi meng-clip kosinus ke [0, 1] sehingga arccos tidak pernah
melampaui 90°. Nilai di bawah **tidak mungkin dihasilkan kode resmi**, dan
sudut Cobb >90° juga tidak masuk akal secara anatomis. Ketiganya dinilai
**"bad"** oleh Kordon.

| GT (utama/atas/bawah) | Baris | Citra (`data/aasce/extracted/train/`) |
|---|---|---|
| **156,39°** / 25,49 / 17,15 | 481 | `sunhl-1th-30-Dec-2016-161 A AP.jpg` |
| **93,80°** / 32,17 / 20,12 | 64 | `sunhl-1th-09-Jan-2017-204 A AP.jpg` |
| **91,06°** / 81,01 / 7,33 | 98 | `sunhl-1th-10-Jan-2017-221 C AP.jpg` |

`TODO`: putuskan perlakuannya — buang ketiganya, atau clip GT ke 90°. Apa pun
pilihannya, sebutkan di paper.

---

## Anomali 3 — vertebra kurang dari 17 pada anotasi terkurasi (3 citra)

> **Ini bukan data rusak.** Anotasi asli **memaksa 17 vertebra pada setiap
> citra** tanpa peduli kondisi sebenarnya. Kordon membuang vertebra yang tidak
> sah, sehingga jumlahnya bervariasi. Yang menyimpang dari kenyataan justru
> anotasi aslinya. Disebut anomali hanya karena melanggar asumsi bentuk tetap
> `(481, 136)` yang dipegang seluruh pipeline — **anomali struktural, bukan
> anomali kualitas.**

**Label dan posisi adalah dua hal berbeda — jangan menyimpulkan dari daftar
label.** Dibandingkan secara geometri (jarak pusat kotak terkurasi ke kotak
asli), inilah yang sebenarnya terjadi:

| Berkas | Vertebra | Kotak asli DIBUANG | Digambar ulang | Perubahan label |
|---|---|---|---|---|
| `sunhl-1th-20-Jan-2017-275 E AP` | 16 | ke-17 (**paling bawah**) | 0 — 16 sisanya identik 0,0 px | semua **+1**: T1→T2 … L4→L5 |
| `sunhl-1th-25-Jul-2016-51 B AP` | 16 | ke-17 (**paling bawah**) | 0 — 16 sisanya identik 0,0 px | tetap T1…L4 |
| `sunhl-1th-06-Jan-2017-188 B AP` | 14 | ke-7 s/d ke-17 (11 kotak) | 8 kotak | T1–T6 tetap, sisanya jadi T10…L5 |

Pada **ketiganya kotak terbawah yang dibuang** — bukan yang teratas, bukan yang
di tengah. Daftar label memang kehilangan `T1` (275 E) atau `T7–T9` (188 B),
tetapi itu akibat penomoran ulang, bukan penghapusan di posisi tersebut.

Catatan Kordon (kolom `Comment` pada `correction_train.csv`), seluruhnya
bernilai `Annotation = bad` dan **`Suitable for training = 0`**:

| Berkas | Correction state | Komentar |
|---|---|---|
| `188 B` | `exclude` | Pergeseran endplate — **celah antar badan vertebra yang teranotasi**, bukan badan vertebranya. Diperbaiki dengan menggeser dan menambah satu plate, disesuaikan mulai Th10 |
| `275 E` | `mediocre` | "Anotasi tergeser satu vertebra. Tidak diperbaiki, kasus aneh, diduga ada **vertebra tambahan**" |
| `51 B` | `exclude` | `bias field` (artefak intensitas citra) |

### Kasus `275 E` — di mana letak "vertebra tambahan" itu?

Kordon mengganti nama setiap kotak **naik satu tingkat** (T1→T2 … L4→L5).
Artinya mereka menilai tulang teratas yang dianotasi sebenarnya **T2**, jadi
anotator **melewatkan T1** — mulai satu tulang terlalu bawah. Rangkaian 17 kotak
yang ditarik dari T2 lalu **kelebihan satu di ujung bawah**, melewati L5 dan
masuk ke wilayah sakrum. Kotak itulah yang dihapus.

Dugaan bahwa tulang berlebih itu **serviks tidak didukung bukti**, karena:

1. Kotak yang dibuang ada di **ujung bawah**, bukan atas
2. Arah penggantian nama **+1**. Kalau anotator keliru memasukkan C7 sebagai T1,
   koreksinya akan berarah **−1**, bukan +1
3. Jumlah vertebra serviks (7) adalah ciri paling lestari pada mamalia; variasi
   jumlah vertebra hampir selalu terjadi di **peralihan lumbosakral**
   (sakralisasi L5 / lumbarisasi S1, prevalensi ~10%) atau torakolumbal
4. Skema anotasi ini **tidak pernah memakai label serviks** — kosakatanya hanya
   T1–T12 dan L1–L5

Hipotesis yang paling sesuai bukti: **L6 hasil lumbarisasi S1**, bukan tambahan
di leher. Tetapi Kordon sendiri menulis "diduga" dan **memilih tidak
memperbaikinya**, jadi ini tetap hipotesis. `TODO`: butuh penilaian radiolog
kalau mau dipakai dalam tulisan.

### Mode kegagalan — yang keras vs yang diam

Diuji langsung pada ketiga berkas:

| Jalur | Akibat | Bahaya |
|---|---|---|
| `reshape(17, 4, 2)` | `ValueError` | Aman — gagal keras |
| `cobb_angles(...)` | `ValueError: butuh bentuk (68, 2)` | Aman — gagal keras |
| **Pemasangan label berdasarkan URUTAN** | **tidak ada error** | **Berbahaya** |

Jalur ketiga inilah masalahnya. Array valid, jumlah masuk akal, loader jalan,
tetapi setiap landmark dipasangkan ke vertebra yang salah:

| Berkas | Label salah pasang | Contoh |
|---|---|---|
| `275 E` | **16 dari 16** | T1→T2, T2→T3, T3→T4, … semua tergeser satu |
| `188 B` | **8 dari 14** | T7→T10, T8→T11, T9→T12, T10→L1, … |

**Aturan:** pasangkan landmark memakai atribut `id` pada XML, **jangan** urutan
kemunculan. Padding di ujung tidak menyelamatkan, karena pada `188 B` yang
hilang ada di tengah.

Ketiganya sudah ditandai **tidak layak latih** oleh Kordon, jadi membuangnya
didukung pembuat datanya sendiri. Tetapi lihat catatan di bawah — kolom
kelayakan itu mencakup jauh lebih banyak citra.

---

## Anomali 4 — citra Spinal-AI2024 tanpa baris ground truth (1 citra)

```
data/spinal-ai2024/repo/Spinal-AI2024-subset3/008152.jpg
```

Rekonsiliasi lengkap:

| Berkas | Jumlah |
|---|---|
| Citra (5 subset x 4000) | 20.000 |
| `Cobb_spinal-AI2024-train_gt.txt` | 15.999 (rentang `000001.jpg`–`016000.jpg`) |
| `Cobb_spinal-AI2024-test_gt.txt` | 4.000 (rentang `016001.jpg`–`020000.jpg`) |
| **Total baris GT** | **19.999** |

Tidak ada baris GT yatim, dan tidak ada nama berkas yang duplikat antar subset.
Persis satu citra yang tidak punya baris GT.

**Konsekuensi:** loader yang memasangkan citra dengan label **berdasarkan urutan
atau indeks akan menggeser seluruh label sesudah `008152.jpg`.** Cocokkan
berdasarkan nama berkas.

---

## Anomali 5 — XML uji tanpa baris penilaian kualitas (1 berkas)

```
data/zenodo-curated/ann_test/sunhl-1th-28-Feb-2017-239 C AP.xml
```

`ann_test` berisi 128 XML, `correction_test.csv` hanya 127 baris. Selisihnya
tepat berkas di atas: ia punya anotasi tetapi tidak punya penilaian kualitas.
Tidak ada baris CSV yang yatim.

**Konsekuensi:** saat menyilangkan anotasi uji dengan penilaian kualitas, berkas
ini akan hilang diam-diam kalau digabung dengan `inner join`. Angka sebaran
kualitas uji (good 65 / medium 15 / bad 47) berjumlah 127, bukan 128.

---

## Catatan

Anomali 1, 2, dan 3 seluruhnya berada di **split latih**, jadi terpengaruh
langsung oleh keputusan Consistent Split (431/50). Putuskan penanganannya
**sebelum** membekukan split, bukan sesudah.

---

## Kolom kelayakan latih — lebih luas dari ketiga anomali di atas

`correction_train.csv` punya kolom `Suitable for training` yang **berbeda** dari
kolom kualitas `Annotation`:

| | Suitable = 1 | Suitable = 0 |
|---|---|---|
| `good` | 298 | 0 |
| `medium` | 56 | 25 |
| `bad` | 74 | 28 |
| **total** | **428** | **53** |

Jadi **53 citra ditandai tidak layak latih**, bukan hanya 3 yang jadi anomali 3.
Sebaliknya, 74 citra ber-anotasi `bad` tetap dinilai layak — karena sudah
diperbaiki (`Correction state`: `done` 116, `mediocre` 41, `exclude` 11,
`na` 312, `todo` 1).

**Ini membedakan dua hal yang mudah tertukar:** `Annotation` menilai kualitas
anotasi apa adanya, sedangkan `Suitable for training` adalah putusan akhir
setelah koreksi. Menyaring dengan `Annotation != bad` akan membuang 74 citra
yang sebenarnya layak, dan tetap menyisakan 25 citra `medium` yang tidak layak.
**Pakai kolom `Suitable for training` untuk menyaring**, bukan `Annotation`.

`TODO`: putuskan apakah memakai 481 citra penuh, 428 yang layak, atau 478
(membuang hanya anomali 3). Apa pun pilihannya, sebutkan di paper.

Catatan teknis: `correction_train.csv` berpemisah **titik koma**, ber-BOM, dan
**valid UTF-8**. Baca dengan `encoding="utf-8-sig", delimiter=";"`.
