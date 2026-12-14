# Spesifikasi format landmark — baca sebelum menulis `src/geometry/`

Diturunkan 2026-09-07 dengan **verifikasi silang** antara anotasi asli
AASCE (`landmarks.csv`) dan anotasi terkurasi Kordon (XML, Zenodo
DOI 10.5281/zenodo.4413665), memakai dimensi piksel citra sebagai
penghubung. Bukan hasil membaca dokumentasi — dokumentasinya memang
tidak menyebutkan hal-hal di bawah ini.

Ada tiga jebakan. Ketiganya diam: pipeline tetap jalan, angka tetap
keluar, hasilnya salah.

---

## Jebakan 1 — `landmarks.csv` BUKAN pasangan (x,y) berselang-seling

Satu baris berisi 136 nilai. Naluri pertama adalah membacanya sebagai
`x1,y1,x2,y2,...`. **Itu salah.** Tata letaknya adalah semua x dulu,
baru semua y:

```
kolom 1..68    = x1 .. x68     (ternormalisasi terhadap LEBAR citra)
kolom 69..136  = y1 .. y68     (ternormalisasi terhadap TINGGI citra)
```

Jadi titik ke-`k` adalah `(kolom[k], kolom[68+k])`.

**Bukti** — citra `sunhl-1th-02-Jan-2017-162 A AP.jpg`, berukuran
755x2125, vertebra T1 pada XML terkurasi = `361,72 503,74 498,117 351,110`:

| | nilai csv | dihitung | dari XML | cocok |
|---|---|---|---|---|
| kolom 1 | 0,47815 | x = 0,47815 x 755 = 361,0 | 361 | ya |
| kolom 69 | 0,033882 | y = 0,033882 x 2125 = 72,0 | 72 | ya |
| kolom 2 | 0,66623 | x = 0,66623 x 755 = 503,0 | 503 | ya |
| kolom 70 | 0,034824 | y = 0,034824 x 2125 = 74,0 | 74 | ya |

Cocok sampai pembulatan piksel. Membaca berselang-seling akan
menghasilkan koordinat yang tampak masuk akal (semua di rentang [0,1])
tapi menunjuk ke tempat yang salah sama sekali — tidak akan ada error
runtime yang memberi tahu kamu.

## Jebakan 2 — normalisasi memakai sumbu yang berbeda

`x` dibagi lebar, `y` dibagi tinggi. Karena rasio aspek citra AASCE
sangat bervariasi (359x973 sampai 1427x3755), **satuan x dan y tidak
sebanding**. Menghitung jarak Euclidean langsung di ruang ternormalisasi
memberi hasil yang salah. Kembalikan ke piksel dulu, atau normalisasi
ulang dengan satu skala yang sama untuk kedua sumbu.

Ini bersambung dengan catatan rasio aspek di knowledge base §5: resize
paksa ke ukuran tetap mengubah rasio aspek, dan itu **mengubah sudut**.

## Jebakan 3 — urutan sudut vertebra berbeda antara dua sumber

Kedua sumber mengurutkan 68 titik sebagai 17 vertebra x 4 sudut,
berurutan dari T1 ke bawah. Tapi urutan keempat sudutnya **tidak sama**:

| Sumber | Urutan sudut per vertebra |
|---|---|
| `landmarks.csv` asli (AASCE) | kiri-atas, kanan-atas, **kiri-bawah, kanan-bawah** |
| XML terkurasi (Zenodo) | kiri-atas, kanan-atas, **kanan-bawah, kiri-bawah** |

Jadi titik ke-3 dan ke-4 dalam tiap vertebra tertukar. Untuk
menggabungkan kedua sumber, tukar keduanya.

**Bagaimana ini ketahuan:** perbandingan pertama memberi rata-rata
pergeseran 97,9 px pada *setiap* citra — termasuk citra yang menurut
lembar koreksi Kordon tidak diubah sama sekali. Angka yang mustahil itu
yang menyingkap kesalahan pemetaan. Setelah ditukar, 362 citra menjadi
identik persis. **Ini kenapa perbandingan seperti ini layak ditulis
unit test-nya** (knowledge base §9).

---

## Verifikasi silang yang lolos

Setelah ketiga hal di atas ditangani, 478 dari 481 citra terbandingkan
(tiga sisanya dibahas di bawah). Pergeseran rata-rata per landmark
disilangkan dengan kolom kualitas `Annotation` pada
`correction_train.csv`:

| Nilai Kordon | identik (<0,5 px) | kecil (0,5–5) | sedang (5–20) | besar (>20) | total |
|---|---|---|---|---|---|
| good | 282 | 15 | 1 | 0 | 298 |
| medium | 61 | 17 | 3 | 0 | 81 |
| bad | 19 | 3 | 4 | **73** | 99 |

**Seluruh 73 koreksi besar jatuh tepat di citra bernilai "bad", dan
tidak ada satu pun di "good" atau "medium".** Dekode format di atas dan
penilaian kualitas Kordon saling mengonfirmasi. Kalau dekodenya keliru,
tabel ini akan tampak acak.

## Tiga citra dengan vertebra kurang dari 17

Anotasi terkurasi **tidak selalu berisi 17 vertebra**:

| Citra | Jumlah vertebra |
|---|---|
| `sunhl-1th-06-Jan-2017-188 B AP.jpg` | 14 |
| `sunhl-1th-20-Jan-2017-275 E AP.jpg` | 16 |
| `sunhl-1th-25-Jul-2016-51 B AP.jpg` | 16 |

Anotasi asli selalu memaksa 17. Kordon membuang vertebra yang tidak
sah. **Konsekuensi desain:** kepala model dengan keluaran tetap 68
titik tidak bisa langsung dilatih pada anotasi terkurasi tanpa
penanganan khusus. Putuskan sejak awal — buang ketiga citra ini, atau
rancang kepala yang menerima jumlah vertebra variabel. Jangan biarkan
loader diam-diam mem-padding.
