# Laporan eksplorasi dataset AASCE MICCAI 2019

Dibangkitkan oleh `scripts/explore_data.py`. Seluruh angka di berkas ini dihitung dari data yang terunduh, bukan disalin dari literatur.

## (a) Jumlah citra dan distribusi ukuran

- Citra pada `train/`: **481**
- Baris `angles.csv`: **481**
- Baris `landmarks.csv`: **481** x 136 kolom
- Citra gagal dibaca: **0**

| Besaran | Min | Median | Rerata | Maks |
|---|---|---|---|---|
| Lebar (px) | 355 | 854 | 849 | 1427 |
| Tinggi (px) | 973 | 2360 | 2280 | 3755 |
| Rasio tinggi/lebar | 1.78 | 2.69 | 2.74 | 4.34 |

Ukuran unik: **474** dari 481 citra. Citra terkecil 355x1242, terbesar 1427x3755.

Rasio aspek berkisar 1.78 sampai 4.34. Resize paksa ke ukuran tetap akan mendistorsi rasio ini, dan distorsi rasio aspek MENGUBAH sudut (knowledge base Sec. 5).

## (b) Visualisasi landmark

Empat citra dipilih mewakili tiap kategori keparahan (citra pertama yang memenuhi kriteria, deterministik).

| Berkas | Kategori | Ukuran | GT (3 sudut) | Hitungan (utama/atas/bawah) |
|---|---|---|---|---|
| `sunhl-1th-05-Jan-2017-174 A AP.jpg` | tidak skoliosis (<10 deg) | 891x2588 | 8.7 / 1.6 / 1.7 | 8.7 / 1.6 / 1.7 |
| `sunhl-1th-03-Jan-2017-164 A AP.jpg` | ringan (10-30 deg) | 547x1974 | 17.9 / 7.0 / 1.1 | 17.9 / 7.0 / 1.1 |
| `sunhl-1th-02-Jan-2017-162 A AP.jpg` | sedang (30-45 deg) | 755x2125 | 41.1 / 14.6 / 40.1 | 41.1 / 14.6 / 40.2 |
| `sunhl-1th-02-Jan-2017-162 B AP.jpg` | berat (>45 deg) | 1078x2364 | 59.2 / 51.5 / 3.3 | 59.2 / 51.5 / 3.3 |

PNG tersimpan di `results/eda/` (`03-overlay-*.png`). Panel kiri citra asli, panel kanan overlay 68 landmark, kotak vertebra berlabel T1..L5, dan dua garis endplate kuning putus-putus yang membentuk sudut Cobb utama.

## (c) + (d) Konversi landmark -> sudut Cobb, dan validasinya

Implementasi ada di `src/geometry/cobb.py`, mengikuti kode evaluasi resmi challenge (`cobb_evaluate.py`, alih bahasa dari versi MATLAB MICCAI). Masukan berupa koordinat PIKSEL.

Citra terhitung: **481** dari 481.

### Pemetaan kolom `angles.csv`

Kolom `angles.csv` tidak berlabel. Pemetaan ditentukan secara empiris dengan menguji keenam permutasi:

| Permutasi (utama, atas, bawah) -> kolom | MAE (deg) |
|---|---|
| utama->kol1, atas->kol2, bawah->kol3 | 0.2179 |
| utama->kol1, atas->kol3, bawah->kol2 | 9.1250 |
| utama->kol2, atas->kol1, bawah->kol3 | 12.8075 |
| utama->kol3, atas->kol2, bawah->kol1 | 13.3756 |
| utama->kol2, atas->kol3, bawah->kol1 | 17.5164 |
| utama->kol3, atas->kol1, bawah->kol2 | 17.5737 |

Permutasi terbaik jauh memisah dari sisanya, jadi pemetaannya tidak ambigu: **kolom 1 = utama, kolom 2 = atas, kolom 3 = bawah**.

### Selisih terhadap ground truth

| Sudut | MAE (deg) | Median |err| | P95 |err| | Maks |err| | Korelasi | GT rerata |
|---|---|---|---|---|---|---|
| kolom 1 (utama) | 0.151 | 0.002 | 0.006 | 66.390 | 0.9876 | 38.74 |
| kolom 2 (atas) | 0.078 | 0.002 | 0.006 | 25.487 | 0.9960 | 19.70 |
| kolom 3 (bawah) | 0.425 | 0.002 | 0.007 | 40.663 | 0.9754 | 18.46 |
| **gabungan** | **0.218** | 0.002 | 0.006 | 66.390 | 0.9898 | 25.63 |

SMAPE (metrik resmi) antara hitungan dan ground truth: **0.3678 %**

Proporsi citra dengan galat maksimum di bawah ambang:

| Ambang (deg) | 0.01 | 0.10 | 0.50 | 1.00 | 5.00 |
|---|---|---|---|---|---|
| Citra | 95.8% | 96.9% | 97.1% | 97.1% | 97.7% |

### Cabang logika yang terpakai

| Cabang | Jumlah citra |
|---|---|
| C | 73 |
| S-atas | 255 |
| S-bawah | 153 |

### Citra yang tidak cocok, dan sebabnya

Rerata di atas menyembunyikan sekelompok kecil citra yang meleset jauh. Sebanyak **14 dari 481 citra (2.9%)** berselisih lebih dari 1 deg.

| Berkas | Galat maks (deg) | Cabang terpakai | Rasio ambang | Keterangan |
|---|---|---|---|---|
| `sunhl-1th-09-Jan-2017-197 D AP.jpg` | 3.06 | S-atas | 0.942 | cocok persis cabang **S-bawah** |
| `sunhl-1th-09-Jan-2017-204 A AP.jpg` | 3.80 | C | 0.985 | tidak terjelaskan |
| `sunhl-1th-10-Jan-2017-221 C AP.jpg` | 33.07 | S-atas | 0.956 | tidak terjelaskan |
| `sunhl-1th-10-Jan-2017-234 B AP.jpg` | 5.24 | S-atas | 0.985 | cocok persis cabang **S-bawah** |
| `sunhl-1th-10-Jan-2017-235 D AP.jpg` | 21.18 | S-atas | 0.943 | cocok persis cabang **S-bawah** |
| `sunhl-1th-10-Jan-2017-254 C AP.jpg` | 20.32 | S-atas | 0.952 | cocok persis cabang **S-bawah** |
| `sunhl-1th-10-Jan-2017-254 D AP.jpg` | 17.71 | S-atas | 0.966 | cocok persis cabang **S-bawah** |
| `sunhl-1th-11-Jan-2017-254 F AP.jpg` | 15.48 | S-atas | 0.991 | cocok persis cabang **S-bawah** |
| `sunhl-1th-11-Jan-2017-254 G AP.jpg` | 12.94 | S-atas | 0.992 | cocok persis cabang **S-bawah** |
| `sunhl-1th-20-Jul-2016-coronal3.jpg` | 7.53 | C | 1.193 | cocok persis cabang **S-bawah** |
| `sunhl-1th-21-Jul-2016-27 A AP.jpg` | 3.50 | S-atas | 0.982 | cocok persis cabang **S-bawah** |
| `sunhl-1th-24-Jul-2016-28 B AP.jpg` | 40.66 | S-atas | 0.923 | cocok persis cabang **S-bawah** |
| `sunhl-1th-26-Jul-2016-90 A AP.jpg` | 12.74 | S-atas | 0.986 | cocok persis cabang **S-bawah** |
| `sunhl-1th-30-Dec-2016-161 A AP.jpg` | 66.39 | S-atas | 0.938 | tidak terjelaskan |

**11 dari 14** citra ini cocok PERSIS (<= 0,02 deg) dengan cabang logika yang lain, dan rasio ambangnya hampir semuanya berdempetan di sekitar 1,0. Jadi ini bukan galat implementasi geometri, melainkan ketidaksepakatan pemilihan cabang di dekat ambang. Lihat bagian (e).

Selain itu, **3 citra punya sudut ground truth melebihi 90 deg** (terbesar 156.39 deg). Kode resmi meng-clip kosinus ke [0, 1], sehingga arccos-nya tidak pernah melampaui 90 deg -- nilai seperti ini **tidak mungkin dihasilkan** oleh kode evaluasi resmi. Berarti `angles.csv` dibangkitkan oleh varian kode yang berbeda. Sudut Cobb di atas 90 deg juga tidak masuk akal secara anatomis:

- `sunhl-1th-09-Jan-2017-204 A AP.jpg` -> 93.80 / 32.17 / 20.12
- `sunhl-1th-10-Jan-2017-221 C AP.jpg` -> 91.06 / 81.01 / 7.33
- `sunhl-1th-30-Dec-2016-161 A AP.jpg` -> 156.39 / 25.49 / 17.15

### Bukti: koordinat ternormalisasi memberi sudut yang salah

Menghitung sudut langsung di ruang ternormalisasi (tanpa mengembalikan ke piksel) menggeser sudut utama sebesar **rerata 22.68 deg, median 22.70 deg, maksimum 44.62 deg**. Ini bukan galat pembulatan -- ini konsekuensi x dan y dinormalisasi terhadap sumbu berbeda (`docs/landmark-format.md` jebakan 2).

### Distribusi keparahan (dihitung ulang dari `angles.csv`)

| Kategori | Jumlah | Rerata sudut maks |
|---|---|---|
| Tidak skoliosis (<10 deg) | 18 | 8.46 |
| Ringan (10-30 deg) | 155 | 21.32 |
| Sedang (30-45 deg) | 157 | 37.57 |
| Berat (>45 deg) | 151 | 61.44 |

## (e) Kerapuhan ambang pemilihan cabang

Kode resmi memilih rumus sudut kedua dan ketiga lewat satu ambang: `(y_apex_atas + y_apex_bawah) / tinggi < 1,0`. Ambang ini tajam, dan citra yang rasionya dekat 1,0 bisa berpindah cabang hanya karena pergeseran landmark kecil.

| Jarak rasio ke ambang | Jumlah citra | % | Lompatan sudut rerata | Lompatan maks |
|---|---|---|---|---|
| < 0.05 | 27 | 5.6% | 11.8 deg | 33.1 deg |
| < 0.10 | 55 | 11.4% | 12.7 deg | 41.8 deg |
| < 0.20 | 162 | 33.7% | 16.3 deg | 73.2 deg |

Kalau cabang bertukar, sudut yang dihasilkan bergeser **rerata 18.0 deg, median 14.2 deg, maksimum 73.2 deg** (seluruh 481 citra). Sebanyak 186 citra akan bergeser lebih dari 20 deg.

## (f) Citra dengan vertebra != 17 pada anotasi terkurasi

Anotasi asli **selalu** memaksa 17 vertebra. Kordon membuang yang tidak sah. Ini bukan data rusak -- justru koreksi yang lebih benar, yang kebetulan melanggar asumsi bentuk tetap.

Ditemukan **3 citra**. Perbandingan dilakukan secara geometri (jarak pusat kotak), bukan dari daftar label:

| Berkas | Vertebra | Kotak asli dibuang | Digambar ulang | Label |
|---|---|---|---|---|
| `sunhl-1th-06-Jan-2017-188 B AP.jpg` | 14 | ke-7 s/d ke-17 (11 kotak) | 8 | T1…L5 |
| `sunhl-1th-20-Jan-2017-275 E AP.jpg` | 16 | ke-17 (paling bawah) | 0 | T2…L5 |
| `sunhl-1th-25-Jul-2016-51 B AP.jpg` | 16 | ke-17 (paling bawah) | 0 | T1…L4 |

Perhatikan: pada seluruh kasus yang dibuang adalah **kotak paling bawah**, bukan yang teratas atau di tengah. Daftar label memang kehilangan T1 atau T7-T9, tapi itu akibat penomoran ulang. Rincian dan tafsir anatomisnya di `docs/anomali-data.md`.
