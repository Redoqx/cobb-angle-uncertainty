# Penjelasan Kode

Dokumen ini menjelaskan **apa yang dikerjakan kode, kenapa dirancang begitu, dan
di mana jebakannya**. Untuk spesifikasi format data mentah lihat
[`landmark-format.md`](landmark-format.md); untuk arah penelitian lihat
[`kb-skoliosis-cobb-angle.md`](kb-skoliosis-cobb-angle.md).

Keadaan per 2026-10-26: seluruh modul eksperimen sudah ada. Bagian 2 dan 3
di bawah menjelaskan dua berkas tertua secara rinci baris demi baris; modul
yang ditulis kemudian dijelaskan di Bagian 5.

| Berkas | Peran |
|---|---|
| `src/geometry/cobb.py` | Konversi 68 landmark → 3 sudut Cobb. **Inti proyek** |
| `src/geometry/cobb_batch.py` | Versi tervektorisasi, syarat K8 bagi Monte Carlo |
| `src/data/` | Pemuat, anotasi, praproses, augmentasi satu-affine |
| `src/models/` | MobileNetV3-Small + kepala regresi; rugi NLL Gaussian |
| `src/uncertainty/` | Perambatan Monte Carlo (T5), conformal terpisah (T6) |
| `src/eval/` | Metrik akurasi, metrik ketidakpastian, pengukuran efisiensi |
| `src/runtime.py` | Penyetelan OpenMP; **wajib diimpor paling awal** |
| `scripts/explore_data.py` | Eksplorasi data, validasi, gambar untuk slide |
| `scripts/download_data.sh` | Unduh 3 dataset + verifikasi MD5 |
| `scripts/make_split.py` | Membekukan pembagian 331/100/50 |
| `scripts/train_baseline.py` | T3, model titik tunggal |
| `scripts/train_hetero.py` | T4, kepala heteroskedastik; juga varian dropout T8 |
| `scripts/eval_uncertainty.py` | T5–T7 dalam satu jalan, tiga sumber ketidakpastian |
| `scripts/figures_uq.py` | Gambar naskah dari hasil, label bahasa Inggris |
| `scripts/check_data.py`, `check_uq.py` | 18 + 28 pemeriksaan |
| `scripts/ringkas_hasil.py` | Rerata ± simpangan baku lima seed |
| `notebooks/eksplorasi.ipynb` | Versi interaktif skrip eksplorasi, contoh acak |
| `scripts/build_slides.py` | Bangun presentasi PPTX dari temuan terverifikasi |

---

## 1. Alur data menyeluruh

```
data/aasce/extracted/
├── train/*.jpg          481 citra, ukuran beragam (355x1242 .. 1427x3755)
└── train_txt/
    ├── filenames.csv    481 baris, nama berkas
    ├── landmarks.csv    481 x 136, ternormalisasi
    └── angles.csv       481 x 3, sudut ground truth

                    │
                    │  denormalize(baris, lebar, tinggi)
                    ▼
            array (68, 2) dalam PIKSEL
                    │
                    │  cobb_angles(pts, tinggi)
                    ▼
        {main, upper, lower, branch, crit, alt, apex, mid_p}
                    │
                    │  bandingkan dengan angles.csv
                    ▼
              MAE, SMAPE, korelasi
```

Titik terpenting: **konversi ke piksel wajib dilakukan sebelum menghitung
sudut.** Alasannya di bagian 2.2.

---

## 2. `src/geometry/cobb.py`

Implementasi mengikuti kode evaluasi resmi challenge (`cobb_evaluate.py`, yang
di kepalanya menyatakan diri alih bahasa dari versi MATLAB panitia MICCAI).
Ditulis ulang tanpa ketergantungan OpenCV, tetapi **urutan operasi
aritmetikanya dipertahankan** supaya hasilnya sebanding.

### 2.1 Konstanta dan urutan sudut

```python
N_VERTEBRA = 17
N_POINTS   = 68                  # 17 vertebra x 4 sudut

ORDER_AASCE  = ("kiri-atas", "kanan-atas", "kiri-bawah", "kanan-bawah")
ORDER_KORDON = ("kiri-atas", "kanan-atas", "kanan-bawah", "kiri-bawah")
```

Kedua sumber data memakai **urutan sudut yang berbeda**. Ini bukan detail
kosmetik — lihat 2.6.

### 2.2 `denormalize(row136, width, height)`

Mengubah satu baris `landmarks.csv` menjadi array `(68, 2)` piksel.

```python
return np.stack([row[:68] * width, row[68:] * height], axis=1)
```

Dua hal yang tidak terdokumentasi di dataset aslinya:

**Tata letaknya bukan berselang-seling.** Kolom 1–68 adalah *seluruh* x, kolom
69–136 adalah *seluruh* y. Membacanya sebagai `x1,y1,x2,y2,…` menghasilkan
koordinat yang semuanya masih di rentang [0,1] — tampak masuk akal, menunjuk ke
tempat yang salah, tanpa error apa pun.

**x dan y dinormalisasi terhadap sumbu berbeda.** x dibagi lebar, y dibagi
tinggi. Karena rasio aspek citra berkisar 1,78–4,34, satuan x dan y **tidak
sebanding**. Menghitung sudut langsung di ruang ternormalisasi menggeser sudut
utama **rerata 22,7°, maksimum 44,6°** (terukur pada 481 citra). Itu bukan galat
pembulatan — itu jawaban yang salah.

### 2.3 Geometri sudut Cobb

Inti perhitungannya cuma beberapa baris, tapi perlu dipahami betul.

**Langkah 1 — titik tengah sisi kiri dan kanan tiap vertebra.**

```python
quad      = pts.reshape(17, 4, 2)
left_mid  = (quad[:, 0, :] + quad[:, 2, :]) / 2   # (kiri-atas + kiri-bawah)/2
right_mid = (quad[:, 1, :] + quad[:, 3, :]) / 2   # (kanan-atas + kanan-bawah)/2
```

**Langkah 2 — vektor sumbu mendatar tiap vertebra.**

```python
vec_m = right_mid - left_mid     # (17, 2)
```

Vektor ini mewakili **kemiringan vertebra**. Inilah yang diukur sudut Cobb:
bukan posisi tulang, melainkan seberapa miring satu vertebra relatif terhadap
vertebra lain.

**Langkah 3 — sudut antara SEMUA pasangan vertebra.**

```python
cosine = np.clip(dot_v / mod_v, 0.0, 1.0)
angles = np.arccos(cosine)       # matriks (17, 17) dalam radian
```

`angles[i][j]` = sudut antara vertebra ke-`i` dan ke-`j`. Karena kosinus
di-clip ke [0, 1], **hasil arccos tidak pernah melampaui 90°**. Ini penting:
`angles.csv` memuat tiga nilai di atas 90° (terbesar 156,39°), yang berarti
berkas itu **tidak dibangkitkan oleh kode dengan clip ini**.

**Langkah 4 — sudut utama = pasangan paling miring.**

```python
pos1 = np.argmax(angles, axis=1)   # untuk tiap i, pasangan terbaiknya
maxt = np.amax(angles, axis=1)
pos2 = int(np.argmax(maxt))        # vertebra pembentuk sudut terbesar
angle_main = maxt[pos2] * 180 / np.pi
```

Ini persis definisi klinis sudut Cobb: cari dua vertebra paling miring
berlawanan, ukur sudut antar keduanya.

### 2.4 `is_s_curve(mid_p_v)` — kurva C atau S

`mid_p_v` adalah titik tengah tepi atas dan tepi bawah tiap vertebra (34 titik).
Fungsi ini menguji tiap vertebra berada di **sisi mana** dari garis yang
menghubungkan vertebra teratas dan terbawah:

```python
term1 = (mid_p_v[:num-2, 1] - mid_p_v[num-1, 1]) / dy
term2 = (mid_p_v[:num-2, 0] - mid_p_v[num-1, 0]) / dx
ll = (term1 - term2)              # besaran bertanda: sisi kiri atau kanan
ll_pair = ll @ ll.T               # hasil kali setiap pasangan
return abs(ll_pair.sum() - np.abs(ll_pair).sum()) >= 1e-4
```

Triknya di baris terakhir. Kalau **semua** `ll` bertanda sama, semua hasil kali
positif, sehingga `sum == sum(abs)` → selisihnya nol → kurva **C**. Kalau ada
yang berseberangan, muncul hasil kali negatif → selisihnya tidak nol → kurva
**S**.

Satu penyimpangan yang saya tambahkan: kode resmi membagi `dy` dan `dx` tanpa
penjagaan. Di sini penyebut nol dikembalikan sebagai `False` daripada
menghasilkan `inf`/`nan` diam-diam.

### 2.5 Pemilihan cabang — bagian paling rapuh

Sudut kedua dan ketiga dihitung dengan rumus berbeda tergantung bentuk kurva dan
letaknya. **Ketiga cabang dihitung semuanya**, bukan hanya yang terpilih:

```python
alt = {"C": (...), "S-atas": (...), "S-bawah": (...)}
crit = (mid_p_v[pos2*2, 1] + mid_p_v[pos1[pos2]*2, 1]) / image_height
branch = "C" if not flag_s else ("S-atas" if crit < 1.0 else "S-bawah")
angle_upper, angle_lower = alt[branch]
```

Ini menyimpang dari kode resmi **secara sengaja**. Kode resmi hanya menghitung
cabang terpilih; di sini ketiganya disimpan di `alt` supaya kerapuhan pilihan
itu bisa **diukur**, bukan cuma dikhawatirkan.

Perhatikan juga: kode resmi menulis kriterianya sebagai
`(y_atas + y_bawah) < tinggi_citra`. Karena `y` berskala dengan tinggi citra,
tinggi itu **saling meniadakan** — kriteria sebenarnya adalah rasio tak
berdimensi terhadap ambang 1,0. Di sini ditulis eksplisit sebagai `crit` supaya
sifatnya terlihat.

**Kenapa ini penting.** Ambangnya tajam, tanpa transisi. Terukur pada 481 citra:

| Jarak `crit` ke 1,0 | Citra | Lompatan sudut bila cabang bertukar |
|---|---|---|
| < 0,05 | 27 (5,6%) | rerata 11,8°, maks 33,1° |
| < 0,20 | 162 (33,7%) | rerata 16,3°, maks 73,2° |

Untuk 27 citra, pergeseran landmark yang sangat kecil dapat mengubah sudut yang
dilaporkan sampai 33°. Bandingkan dengan variabilitas antar-pengamat ~5°.

### 2.6 `reorder_kordon_to_aasce(pts)` — jebakan paling berbahaya

```python
return pts.reshape(-1, 4, 2)[:, [0, 1, 3, 2], :].reshape(-1, 2)
```

Kelihatan sepele, wajib dipakai. Anotasi XML Kordon memakai urutan
TL, TR, **BR, BL**, sedangkan `landmarks.csv` memakai TL, TR, **BL, BR**.

Kalau lupa menukar, rumus di 2.3 menghitung:

```
left_mid  = (TL + BR) / 2   →  titik pusat vertebra
right_mid = (TR + BL) / 2   →  titik pusat vertebra juga
vec_m     = right_mid - left_mid  ≈  0
```

Kedua "sisi" jatuh ke titik yang sama, vektornya mendekati nol, dan sudutnya
jadi sampah — **tanpa error, tanpa peringatan**. Uji diri nomor 4 ada khusus
untuk menjaga ini.

### 2.7 Kembalian `cobb_angles`

```python
{
  "main":  float,      # sudut terbesar          (kode resmi: cobb_angle1)
  "upper": float,      # sudut di atas kurva utama (cobb_angle2)
  "lower": float,      # sudut di bawah kurva utama (cobb_angle3)
  "is_s":  bool,       # kurva bentuk S?
  "branch": str,       # "C" | "S-atas" | "S-bawah"
  "crit":  float,      # rasio penentu cabang, ambang 1,0
  "alt":   dict,       # (upper, lower) untuk KETIGA cabang
  "apex":  (int, int), # indeks vertebra pembentuk sudut utama
  "mid_p": ndarray,    # (34, 2) titik tengah sisi kiri/kanan
}
```

Nama `main/upper/lower` **sengaja netral**, bukan PT/MT/TL. Pemetaan ke
nomenklatur klinis adalah penafsiran terpisah yang harus dibuktikan dari data,
bukan diasumsikan — lihat 3.4.

### 2.8 Uji diri

`python src/geometry/cobb.py` menjalankan 4 uji yang **tidak butuh data**:

| # | Sifat yang diuji | Kenapa |
|---|---|---|
| 1 | Tulang belakang lurus → semua sudut 0 | Sanity dasar |
| 2 | Memutar seluruh tulang belakang tidak mengubah sudut | Sudut Cobb itu **antar vertebra**, bukan terhadap sumbu citra |
| 3 | Penukaran urutan bersifat involutif | `f(f(x)) == x` |
| 4 | Memakai urutan salah **memang** merusak hasil | Menjaga jebakan 2.6 tidak terulang diam-diam |

Uji 2 sekaligus memeriksa nilainya: tiap vertebra dimiringkan 3°, jadi beda
vertebra pertama dan terakhir harus **3° x 16 = 48°** persis.

Uji 4 penting secara filosofis: ia menguji bahwa **kesalahan benar-benar
terdeteksi**. Uji yang cuma memeriksa jalur benar tidak akan menangkap jebakan
yang diam.

---

## 3. `scripts/explore_data.py`

Enam bagian, dijalankan berurutan, semuanya menulis ke satu daftar `out` yang
akhirnya disimpan sebagai `results/eda/eda-report.md`.

```bash
python scripts/explore_data.py              # penuh, 481 citra
python scripts/explore_data.py --limit 40   # cepat, untuk uji coba
```

Pola desainnya: setiap fungsi menerima `ds` (data) dan `out` (daftar baris
laporan), lalu menambah barisnya sendiri. **Semua angka di laporan dihitung saat
itu juga**, tidak ada yang ditulis tangan — jadi laporan tidak bisa basi
diam-diam.

### 3.1 `load_dataset()` — bagian (a)

Memuat tiga berkas dan **memeriksa konsistensinya**:

```python
if not (len(names) == angles_gt.shape[0] == landmarks.shape[0]):
    raise SystemExit(...)
if landmarks.shape[1] != 136:
    raise SystemExit(...)
```

Ukuran citra **dibaca dari berkasnya**, tidak diasumsikan — karena 474 dari 481
citra berukuran unik.

### 3.2 `report_sizes()` — bagian (a)

Statistik lebar/tinggi/rasio aspek + dua PNG. Rasio aspek dilaporkan karena
berkaitan langsung dengan keputusan preprocessing (resize paksa mendistorsi
sudut).

### 3.3 `draw_overlay()` dan `make_visuals()` — bagian (b)

Menggambar dua panel: citra asli dan citra dengan overlay. Overlay memuat 68
titik, kotak vertebra berlabel T1–L5, dan **dua garis endplate** yang membentuk
sudut Cobb utama.

Satu detail yang mudah salah — untuk menggambar kotak tertutup dari urutan
AASCE, indeksnya harus `[0, 1, 3, 2]`:

```python
poly = quad[v][[0, 1, 3, 2]]     # TL → TR → BR → BL, bukan 0,1,2,3
```

Memakai `[0,1,2,3]` menghasilkan bentuk pita menyilang, bukan kotak.

Pemilihan citranya **deterministik**: citra pertama yang memenuhi tiap kategori
keparahan. Bukan acak, supaya gambar slide tidak berubah tiap kali dijalankan.

### 3.4 `validate()` — bagian (c) + (d)

Bagian terpenting. Empat hal yang dikerjakan:

**Menentukan pemetaan kolom `angles.csv` secara empiris.** Kolomnya tidak
berlabel. Daripada menebak, seluruh 6 permutasi diuji:

| Permutasi | MAE |
|---|---|
| utama→kol1, atas→kol2, bawah→kol3 | **0,218°** |
| berikutnya yang terbaik | 9,13° |

Jaraknya 40 kali lipat, jadi pemetaannya tidak ambigu. Ini contoh kecil prinsip
yang dipegang di seluruh proyek: **kalau bisa dibuktikan dari data, jangan
diasumsikan.**

**Melaporkan selisih terhadap ground truth.** MAE, median, P95, maksimum,
korelasi, dan SMAPE.

```python
def smape(a, b):
    num = np.abs(a - b).sum(axis=1)          # dijumlah atas KETIGA sudut
    den = (np.abs(a) + np.abs(b)).sum(axis=1)
    return float(np.where(den > 0, num/den, 0.0).mean() * 100.0)
```

Perhatikan SMAPE dijumlahkan atas ketiga sudut dulu, **baru** dirata-ratakan
antar citra. Itu definisi resmi challenge; menghitung SMAPE per sudut lalu
merata-ratakan memberi angka berbeda.

**Menelaah citra yang tidak cocok.** Rerata yang bagus menyembunyikan
sekelompok kecil yang meleset jauh — median 0,002° tapi maksimum 66°. Untuk tiap
citra bermasalah, ketiga cabang alternatif diuji:

```python
galat_alt = {b: np.abs(np.array([r["main"], *v]) - gt[i]).max()
             for b, v in r["alt"].items()}
```

Hasilnya: **11 dari 14 cocok persis (≤0,02°) dengan cabang lain**, dan 3 sisanya
persis ketiga citra ber-GT mustahil. Tidak ada residu yang tidak terjelaskan.

**Membuktikan jebakan rasio aspek secara empiris**, dengan menghitung ulang
seluruh sudut di ruang ternormalisasi dan melaporkan selisihnya.

### 3.5 `report_branch_stability()` — bagian (e)

Mengukur kerapuhan yang ditemukan di 3.4. Untuk tiap citra dihitung `crit` dan
selisih antara cabang `S-atas` dan `S-bawah`:

```python
a, b = r["alt"]["S-atas"], r["alt"]["S-bawah"]
flip.append(max(abs(a[0]-b[0]), abs(a[1]-b[1])))
```

Menghasilkan histogram `crit` dengan garis ambang — memperlihatkan berapa banyak
citra yang duduk tepat di tepi jurang.

### 3.6 `report_vertebra_count()` — bagian (f)

Membandingkan anotasi asli (selalu 17) dengan anotasi terkurasi Kordon.

Yang penting di sini: perbandingan dilakukan **secara geometri**, bukan dari
daftar label.

```python
d = np.hypot(pusat[:,0] - q.mean(0)[0], pusat[:,1] - q.mean(0)[1])
j = int(np.argmin(d))
if d[j] < 0.5: dipakai.add(j)     # kotak yang sama, tidak dipindah
else:          digeser += 1        # kotak digambar ulang
```

Kenapa? Karena menyimpulkan dari daftar label memberi **jawaban yang salah**.
Daftar label `275 E` kehilangan `T1`, yang terkesan vertebra teratas dibuang.
Kenyataannya 16 kotak teratas **identik persis (0,0 px)** dan yang dibuang
adalah kotak **paling bawah** — labelnya cuma dinomori ulang naik satu.

---

## 4. Prinsip desain yang dipakai

**Gagal keras, jangan gagal diam.** `cobb_angles` menolak masukan yang bukan
`(68, 2)`. `load_dataset` menolak berkas yang jumlah barisnya tidak cocok.
Jebakan di data ini semuanya bertipe "tetap jalan, hasilnya salah", jadi
pertahanannya adalah menolak lebih awal.

**Buktikan dari data, jangan asumsikan.** Pemetaan kolom `angles.csv`,
perbandingan anotasi, penentuan cabang — semuanya diuji terhadap data, bukan
disimpulkan dari nama atau urutan.

**Simpan yang tidak terpakai.** `alt` menyimpan ketiga cabang meski cuma satu
yang dipakai. Tanpa itu, kerapuhan ambang tidak akan pernah terukur.

**Nama yang netral untuk hal yang belum terbukti.** `main/upper/lower`, bukan
`PT/MT/TL`. Nama yang terlalu percaya diri menyembunyikan asumsi.

**Laporan dibangkitkan, tidak ditulis tangan.** Setiap angka di
`results/eda/eda-report.md` berasal dari perhitungan saat itu.

---

## 5. Modul eksperimen

### 5.1 `src/data/` — pemuat dan praproses (T2)

`transforms.py` memakai **satu matriks affine** untuk seluruh rangkaian
letterbox, rotasi, dan pencerminan, lalu menerapkannya sekali lewat
`cv2.warpAffine` pada citra dan pada titik dengan matriks yang sama persis.
Alasannya bukan kerapian: `cv2.resize` ke ukuran bulat menerapkan skala
`nw/w` pada x dan `nh/h` pada y, dan setelah pembulatan keduanya berbeda.
Skala yang berbeda per sumbu **mengubah sudut**, dan sudut adalah besaran yang
sedang diukur proyek ini.

`annotations.py` memasangkan anotasi terkurasi lewat **`id` vertebra, bukan
urutan**, dan melempar `AnotasiTakLengkap` untuk tiga citra yang anotasinya
kurang. Ia juga menukar titik ke-3 dan ke-4 tiap vertebra karena XML Kordon
dan AASCE memakai urutan sudut yang berbeda — jebakan paling berbahaya di
proyek ini, sebab tanpa penukaran itu sudutnya menjadi sampah tanpa galat.

`dataset.py` membaca pembagian beku dari `configs/split.yaml` dan mengembalikan
koordinat kanvas **beserta** koordinat piksel asli dan matriks affine
baliknya. Sudut selalu dihitung di piksel asli.

### 5.2 `src/models/` — jaringan dan rugi

`landmark_net.py`: MobileNetV3-Small tanpa kepala klasifikasi, lehernya
memampatkan 576 kanal menjadi 128 lewat konvolusi 1×1 lalu memampatkan ruang
lewat pooling adaptif 8×3. Tanpa pemampatan itu satu lapis penuh dari
576·32·12 akan menelan puluhan juta parameter dan klaim ringan langsung
runtuh. Bias kepala disetel agar prediksi awal berada di tengah kanvas.
`heteroskedastik=True` menambah 136 keluaran log-varians; `dropout=p` hanya
dipakai pembanding MC dropout pada T8.

`losses.py`: NLL Gaussian dengan `log_var` dijepit ke [−10, 4], dan pelatihan
dimulai dengan **pemanasan MSE**. NLL memberi jalan keluar yang murah —
menaikkan varians menurunkan rugi tanpa memperbaiki rerata — jadi rerata
dibenahi lebih dulu.

### 5.3 `src/geometry/cobb_batch.py` — geometri tervektorisasi (syarat K8)

Hasilnya wajib **identik** dengan versi skalar, termasuk pemilihan cabang,
karena logika resminya penuh ambang tajam. `check_uq.py` bagian B
membandingkan keduanya pada 90 bentuk dan menuntut beda nol serta ketiga
cabang tersentuh. Percepatannya 3–4×; yang menentukan bukan rasio itu
melainkan selisih absolutnya, 21 ms versus 90 ms per citra pada T = 1000.

### 5.4 `src/uncertainty/` — T5 dan T6

`propagate.py` mencuplik landmark dari Gaussian yang diprediksi, menjalankan
tiap cuplikan melalui geometri resmi, lalu melihat sebaran sudut yang keluar.
Perambatan analitik tidak dipakai karena peta landmark→sudut memuat arccos,
dua argmax, satu uji tanda, dan satu ambang tajam; turunannya justru tidak
mewakili perilaku fungsi di sekitar ambang, yaitu tepat di tempat yang paling
penting. `frac_cabang_beda` melaporkan pelompatan cabang secara terpisah.

`conformal.py` melakukan split conformal dengan skor ternormalisasi
`|y − ŷ|/σ`, memakai peringkat ke-⌈(n+1)(1−α)⌉ supaya jaminannya berlaku pada
n kecil, dan mengembalikan `inf` — bukan nilai maksimum secara diam-diam —
bila set kalibrasi terlalu kecil untuk tingkat yang diminta. Versi skor
**mutlak** disediakan sebagai pembanding; kalau versi ternormalisasi tidak
lebih sempit pada cakupan yang sama, ketidakpastian model tidak memberi
informasi, dan itu temuan negatif yang dilaporkan.

### 5.5 `src/eval/` — T7

`metrics.py` memuat SMAPE **definisi resmi** (selisih dijumlahkan atas ketiga
sudut lebih dulu, baru dirata-ratakan antar citra) dan `sudut_dari_kanvas`
yang memaksa pemetaan balik sebelum menghitung sudut.

`uq.py` menjawab empat pertanyaan terpisah: apakah intervalnya benar, apakah
berguna, apakah ia tahu citra mana yang sulit, dan apakah ia berguna justru di
dekat ambang keputusan klinis 10°, 25°, dan 45°. Keanggotaan subset
dekat-ambang ditentukan oleh sudut **acuan**, bukan prediksi, supaya dua model
dinilai pada himpunan citra yang sama.

`efisiensi.py` mengukur parameter, FLOPs, dan latensi CPU pada 1 dan 4 utas
(K9), dan melaporkan praproses serta perambatan Monte Carlo **terpisah** dari
inferensi jaringan. Menjumlahkan ketiganya diam-diam menjadi satu angka
"latensi" adalah cara termudah membuat klaim efisiensi yang tak dapat
diperiksa.

---

## 6. Menjalankan

```bash
python src/geometry/cobb.py          # 4 uji diri, tidak butuh data
python -m src.geometry.cobb_batch    # kecocokan dengan versi skalar
python scripts/check_data.py         # 18 pemeriksaan pemuat data
python scripts/check_uq.py           # 28 pemeriksaan modul ketidakpastian
python scripts/explore_data.py       # eksplorasi penuh -> results/eda/
python scripts/make_split.py --check # sidik jari pembagian masih cocok?

python scripts/train_baseline.py --seed 0          # T3
python scripts/train_hetero.py --seed 0            # T4
python scripts/eval_uncertainty.py --seed 0        # T5-T7
python scripts/ringkas_hasil.py results/t5t7       # rerata lima seed
python -m src.eval.efisiensi                       # parameter, FLOPs, latensi
python scripts/figures_uq.py                       # gambar naskah
```

Urutannya tidak bebas: `eval_uncertainty.py` memerlukan bobot tersimpan dari
`train_hetero.py`, dan kuantil conformal harus ditarik dari set kalibrasi
sebelum set uji disentuh.

Lingkungan terverifikasi: Python 3.11.16, NumPy 2.4.6, OpenCV 5.0.0,
Matplotlib 3.11.1. `cobb.py` hanya butuh NumPy — sengaja, supaya modul intinya
dapat diuji tanpa memasang apa pun yang berat.
