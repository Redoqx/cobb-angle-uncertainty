# Sumber Data — status dan cara unduh

Dicek: 2026-09-07.

## AASCE MICCAI 2019 / SpineWeb Dataset 16

| Hal | Status |
|---|---|
| Sumber resmi `spineweb.digitalimaginggroup.ca` | **OFFLINE** — domain tidak lagi resolve (DNS gagal) |
| `aasce19.grand-challenge.org` | Halaman hidup, tombol Join ada, tapi hanya menunjuk ke SpineWeb yang sudah mati |
| Mirror Kaggle `wahyurahmaniar/aasce-miccai-2019-x-ray-dataset` | **HIDUP**, melayani unduhan anonim tanpa token |

Karena sumber resminya mati, mirror Kaggle dipakai. Konsekuensi yang harus
disadari: isi mirror **tidak diverifikasi terhadap rilis resmi**. Sebelum
dipakai untuk eksperimen, cocokkan jumlah citra (609), jumlah landmark
(68/citra), dan pembagian 481/128 terhadap spesifikasi di knowledge base.
Kalau ada selisih, catat di sini — ini bahan untuk bagian metode di tulisan.

## Spinal-AI2024

Repo GitHub `Ernestchenchen/Spinal-AI2024`, ~527 MB. Citra JPG disimpan
langsung di git (bukan LFS), jadi `git clone --depth 1` cukup — tanpa token.

Isi: 20.000 citra dalam 5 subset @4.000. Rekomendasi penulis: subset1–4
(16.000) sebagai train, subset5 (4.000) sebagai test. Disertai anotasi COCO
(`Spinal-AI2024_train.json` / `_test.json`) dan ground truth tiga sudut Cobb
(`Cobb_spinal-AI2024-{train,test}_gt.txt`).

Repo **tidak mencantumkan lisensi**. Untuk publikasi, pastikan izin
penggunaannya sebelum dipakai — hubungi penulis atau kutip ketentuan di
paper CurvNet (arXiv:2411.12604).

## Reproduksi

```bash
bash scripts/download_data.sh
```

Skrip memuat `.env` bila ada. Saat ini **tidak ada token yang dibutuhkan**;
slot Kaggle di `.env.example` disediakan sebagai cadangan kalau mirror
publiknya suatu saat ditutup.

---

## Hasil verifikasi mirror AASCE (2026-09-07)

Isi zip Kaggle (56 MB, 967 file):

```
train/                    481 file .jpg
train_txt/
  angles.csv              481 baris x 3 kolom  (PT, MT, TL/L)
  landmarks.csv           481 baris x 136 kolom (68 landmark x 2, ternormalisasi)
  filenames.csv           481 baris
  landmarks.mat, landmarks.csv.mat
  train/                  481 file .mat per-citra
```

Penamaan file (`sunhl-1th-02-Jan-2017-162 A AP.jpg`) sesuai rilis
`boostnet_labeldata` yang asli.

**Cek silang distribusi keparahan** terhadap tabel di knowledge base §2.2,
dihitung dari `angles.csv` memakai sudut terbesar per citra:

| Kategori | KB | Terhitung | Rata-rata KB | Rata-rata terhitung |
|---|---|---|---|---|
| <10° | 17 | 18 | 8,35° | 8,46° |
| 10–30° | 156 | 155 | 21,26° | 21,32° |
| 30–45° | 156 | 157 | 37,53° | 37,57° |
| >45° | 152 | 151 | 60,89° | 61,44° |

Selisih ±1–2 citra berasal dari beda aturan batas (`<` vs `≤`) dan/atau sudut
mana yang dipakai menentukan kategori. Rata-rata per kategori sangat rapat.
**Kesimpulan: mirror ini rilis asli, bukan turunan yang diolah ulang.**

### Yang HILANG: test split 128 citra

Mirror hanya berisi 481 citra train. Test split resmi (128 citra) tidak
ditemukan di mirror publik mana pun yang dicek: Kaggle (hanya satu mirror
AASCE, train-only), Hugging Face (nihil untuk "aasce"/"scoliosis"), Zenodo
(nihil), dan repo GitHub terkait (tidak ada yang membundel data).

**Implikasi untuk desain eksperimen:** pakai **Consistent Split** (431 latih /
50 uji, seluruhnya dari 481 citra train resmi) yang sudah disebut di KB §2.2,
bukan Official Split. Ini bukan kompromi diam-diam — Consistent Split adalah
konvensi yang dipakai sebagian literatur justru karena label test tidak
tersedia luas. Yang penting: **sebut splitnya secara eksplisit** dan jangan
bandingkan angka dengan paper yang memakai Official Split (KB §13).

---

## Hasil verifikasi Spinal-AI2024 (2026-09-07)

`git clone --depth 1` berhasil, 694 MB di disk (termasuk `.git`).

```
Spinal-AI2024-subset1..5/     4.000 .jpg masing-masing = 20.000 total  ✓
Cobb_spinal-AI2024-train_gt.txt   15.999 baris  (lihat catatan di bawah)
Cobb_spinal-AI2024-test_gt.txt     4.000 baris  ✓ lengkap, 016001–020000
annotations/Spinal_AI2024_train__annotation.json   COCO, 208 MB (dgn test)
annotations/Spinal_AI2024_test_annotation.json
image_similarity_checklist.xlsx
```

Format GT sudut: `nama_file,PT,MT,TL` — contoh `000001.jpg,2.87,11.01,8.87`.

**Cacat yang ditemukan:** `Cobb_spinal-AI2024-train_gt.txt` punya 15.999 baris,
bukan 16.000. Yang hilang adalah **`008152.jpg`**. Citranya ada
(`Spinal-AI2024-subset3/008152.jpg`) dan direferensikan di anotasi COCO, tapi
tidak punya baris sudut Cobb. Buang satu citra ini dari set latih, atau ambil
sudutnya dari anotasi COCO. Jangan biarkan loader diam-diam salah-align —
kalau loader kamu memasangkan citra ke GT berdasarkan urutan indeks, satu
baris hilang akan menggeser **seluruh** label sesudahnya.

**Lisensi masih tidak jelas** — repo tidak mencantumkan lisensi apa pun.
Selesaikan ini sebelum dataset masuk ke tulisan yang diterbitkan.

---

## Dataset ketiga: anotasi terkurasi Kordon (Zenodo)

**DOI 10.5281/zenodo.4413665** — terverifikasi resolve. Judul: *Curated
annotations for SpineWeb Dataset 16*, Florian Kordon, 2021, v1.0.0.
Paper penaungnya: Kordon, Maier & Kunze, *Latent Shape Constraint for
Anatomical Landmark Detection on Spine Radiographs*, BVM 2021
(DOI 10.1007/978-3-658-33198-6_85).

Kelima berkas diunduh dan **kelima checksum MD5 cocok persis** dengan
yang tercatat di rekaman Zenodo:

```
annotations_train.zip   396 KB -> ann_train/  481 file .xml
annotations_test.zip    106 KB -> ann_test/   128 file .xml
correction_train.csv     42 KB   481 baris data
correction_test.csv      19 KB   127 baris data
correction.xlsx         165 KB
```

Nama file XML train **cocok 1:1 dengan 481 citra dari mirror Kaggle** —
tidak ada yang berlebih maupun kurang di kedua sisi.

### Kenapa ini penting

Anotasi asli AASCE mengandung label noise. Kordon mendokumentasikannya:
pergeseran badan vertebra, corner point terbalik, pertukaran indeks
vertebra (L5 di posisi T1), vertebra tumpang tindih, duplikat titik,
dan posisi yang tidak masuk akal secara anatomis. Lembar koreksinya
memberi **nilai kualitas per citra**:

| Nilai | Train (481) | Test (127) |
|---|---|---|
| good | 298 | 65 |
| medium | 81 | 15 |
| bad | 102 | 47 |
| ditandai tidak layak latih | 53 | 21 |

Artinya **21% citra latih dan 37% citra uji resmi** punya anotasi yang
dinilai buruk. Sebagian besar paper di bidang ini melatih dan
mengevaluasi di atas angka-angka itu tanpa menyebutkannya.

Besarnya koreksi sudah dikuantifikasi — lihat `landmark-format.md`.
Ringkasnya: 362 dari 478 citra tidak berubah sama sekali, sementara 73
citra bergeser >20 px rata-rata per landmark, dan **seluruh 73 itu
persis citra bernilai "bad"**.

### Yang masih tidak menutup gap test split

`ann_test/` berisi **128 anotasi** — yaitu label untuk test split resmi.
Tapi **citranya tetap tidak ada**. Yang kita punya sekarang adalah
label tanpa gambar. Rencana Consistent Split (431/50) tetap berlaku.

Nilai tambahannya: nama ke-128 berkas test kini diketahui, jadi kalau
suatu saat citra ujinya ditemukan, labelnya sudah siap.

### Lisensi

BibTeX DataCite mengembalikan `copyright = {Restricted Access}`,
padahal `access_right` pada API Zenodo bernilai `"open"` dan berkasnya
terunduh tanpa autentikasi. Kontradiksi ini perlu diselesaikan sebelum
publikasi — hubungi penulis kalau perlu.
