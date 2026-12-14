# X1 — Kontrol Positif σ Oracle, Plafon Peringkat, dan Dekomposisi Galat

Tanggal: 2026-11-16. Tahap pertama roadmap diagnosis (pivot judul ke "diagnosis
kegagalan adaptivitas").

Skrip dan keluaran:
- `scripts/x1_kontrol_oracle.py` → `results/x1-kontrol-oracle.json`. Rancangan
  ditetapkan sebelum hasil dilihat.
- `scripts/x1b_plafon_peringkat.py` → `results/x1b-plafon-peringkat.json`.
  **Eksploratif**: dirancang sesudah X1 dilihat.

Bahan bersama ada di `scripts/x_bersama.py`. Landmark acuan dibaca dari dataset
lokal, hanya hidup di memori, dan tidak ditulis ke berkas.

Pemeriksaan yang lolos:
- Varian `hat` mereproduksi `sd_mc` naskah persis (selisih 0) di 25
  lengan-seed.
- Galat landmark dari acuan yang dibaca ulang sama dengan `galat_px` cache.
- Sudut acuan yang dihitung ulang dari landmark sama dengan `angles.csv`
  (median selisih 0,00°, p95 0,01°).

Subset:
- **uji**: n = 50, sama dengan naskah.
- **gabung**: n = 150 (kalibrasi + uji). Tidak satu pun citra ini dipakai
  melatih.

## 1. σ oracle pun tidak membuat sebaran memeringkat galat (X1)

Desain X1:
- σ diganti dengan |galat landmark| yang sebenarnya, dalam beberapa bentuk.
- Dosis disamakan dengan RMS σ̂.
- ε (CRN), μ̂, dan galat sudut dibuat sama persis.

ρ(sd, galat sudut utama), lengan `dasar`:

| Varian | uji (n=50) | gabung (n=150) | ρ(sd, keparahan), gabung |
|---|---|---|---|
| σ̂ (naskah) | −0,040 [−0,22, +0,12] | −0,103 [−0,20, −0,01] | −0,506 |
| oracle anisotropik \|e\| | +0,049 | +0,036 [−0,06, +0,13] | −0,273 |
| oracle isotropik | +0,073 | +0,071 [−0,02, +0,17] | −0,172 |
| oracle skalar per citra | +0,141 | +0,076 [−0,03, +0,17] | −0,033 |
| pola σ̂, besaran oracle | +0,058 | +0,024 | −0,334 |
| pola oracle, besaran σ̂ | −0,058 | −0,102 | −0,409 |
| konstan (geometri saja) | −0,015 | −0,086 | −0,206 |
| oracle tanpa penyamaan dosis | +0,034 | +0,007 | −0,255 |

Di kelima lengan polanya sama:
- Varian oracle terbaik hanya mencapai +0,04 sampai +0,14.
- Dari 25 CI varian yang besarannya berasal dari oracle (5 varian × 5
  lengan, subset gabung), hanya dua yang berada di atas nol, keduanya di
  `m-dropout`: isotropik +0,12 dan skalar +0,14.
- **Varian konstan, yaitu σ sama untuk semua citra, sudah menghasilkan
  pembalikan terhadap keparahan**: −0,21 (`dasar`) sampai −0,55
  (`m-ensemble`), kecuali `m-dropout` (+0,20). Pembalikan itu sebagian besar
  datang dari geometri dan rumus, bukan dari σ̂.

**Tafsir.** Jalur "cuplik landmark di sekitar μ̂ → rumus resmi → sd" hampir
buta terhadap galat sudut, bahkan ketika diberi informasi galat yang
sebenarnya. Kesimpulan W1 bahwa "yang gagal adalah informasi di dalam σ̂"
**tidak bertahan**. Kegagalannya terletak di jalur dan target, bukan
(hanya) di σ̂.

## 2. Plafon peringkat: ρ = 0,3 hampir tak tercapai (X1b-a)

Andaikan galat sudut per citra benar-benar berdistribusi N(0, s²) dengan
s = sd_mc citra itu, yaitu kalibrasi per citra yang sempurna. Satu galat yang
terealisasi tetap hanya satu tarikan acak, sehingga ρ(s, |galat|) punya batas
atas yang ditentukan keragaman s antar citra. Koefisien variasi sd_mc adalah
0,21–0,37.

| Lengan | Plafon ρ, uji (n=50) | Plafon ρ, gabung | ρ nyata, gabung |
|---|---|---|---|
| `dasar` | +0,30 [+0,18, +0,41] | +0,30 | −0,10 |
| `plafon` | +0,33 | +0,34 | −0,05 |
| `p-resnet` | +0,33 | +0,31 | −0,19 |
| `m-dropout` | +0,23 | +0,20 | −0,02 |
| `m-ensemble` | +0,28 | +0,26 | −0,25 |

**Akibat untuk naskah:**
- Ambang "adaptivitas sedang ρ ≥ 0,3" berada **tepat di plafon** metode yang
  sempurna sekalipun. Ambang ini harus diganti dengan **ρ relatif terhadap
  plafonnya**.
- Kegagalan tetap nyata. ρ nyata −0,02 sampai −0,25 jauh di bawah plafon
  +0,20 sampai +0,34, dan di subset gabung semua CI ρ nyata berada di bawah
  batas bawah plafon.

## 3. Pada pasangan vertebra tetap, σ̂ hampir mencapai plafonnya (X1b-b)

Desain:
- Pasangan vertebra dipilih sekali pada μ̂.
- Galat yang diukur adalah galat sudut **pasangan itu**: prediksi lawan acuan
  pada dua vertebra yang sama.

| Lengan (gabung) | ρ σ̂ | plafon σ̂ | ρ oracle 8 titik | plafon oracle |
|---|---|---|---|---|
| `dasar` | **+0,150 [+0,06, +0,23]** | +0,23 | +0,217 [+0,12, +0,31] | +0,42 |
| `plafon` | **+0,218 [+0,11, +0,32]** | +0,24 | +0,255 | +0,42 |
| `p-resnet` | **+0,237 [+0,14, +0,33]** | +0,23 | +0,236 | +0,42 |
| `m-dropout` | **+0,145 [+0,04, +0,24]** | +0,23 | +0,210 | +0,41 |
| `m-ensemble` | +0,082 [−0,08, +0,24] | +0,23 | +0,191 | +0,45 |

Empat dari lima lengan memiliki CI di atas nol. Rasio terhadap plafonnya:
`dasar` 64%, `plafon` 90%, `p-resnet` 104%, `m-dropout` 64%, dan
`m-ensemble` 36%.

**σ̂ memang membawa informasi tentang galat sudut antara dua vertebra yang
sama**, sebanding dengan oracle per titik. Informasi itu hilang ketika target
menjadi sudut Cobb resmi, yaitu maksimum atas semua pasangan.

Catatan untuk E2: protokol "tetap" di E2 mengukur sd pasangan tetap terhadap
galat sudut **resmi**. Hasilnya ρ ≈ 0, dan itu benar. Akan tetapi, kesimpulan
"argmax bukan penyebab" di W1 terlalu kuat. Membuang argmax dari
**pencuplikan** memang tidak menolong, karena argmax tetap ada di **target**
(lihat butir 4).

## 4. Dekomposisi: pasangan prediksi hampir selalu berbeda dari pasangan acuan (X1b-c)

Galat sudut utama dipecah menjadi dua suku:

    galat = [θ_pred(P) − θ_acuan(P)]  +  [θ_acuan(P) − θ_acuan(R)]
              suku kemiringan            suku pemilihan (≤ 0)

dengan P = pasangan pilihan prediksi dan R = pasangan pilihan acuan.

| Lengan (gabung) | P ≠ R | var kemiringan | var pemilihan | rerata pemilihan | ρ(\|kem\|, galat) | ρ(\|pil\|, galat) |
|---|---|---|---|---|---|---|
| `dasar` | 87% | 97 | 33 | −5,9° | +0,45 | +0,04 |
| `plafon` | 85% | 96 | 39 | −6,1° | +0,44 | +0,02 |
| `p-resnet` | 85% | 91 | 38 | −5,6° | +0,43 | +0,07 |
| `m-dropout` | 85% | 101 | 35 | −5,7° | +0,50 | +0,05 |
| `m-ensemble` | 81% | 86 | 29 | −4,4° | +0,56 | +0,01 |

Pada 81–87% citra, model memilih pasangan vertebra ujung yang berbeda dari
acuan. Suku pemilihan selalu negatif, rata-rata −4 sampai −6°: pasangan
prediksi, bila diukur pada acuan, lebih kecil dari maksimum acuan. Suku
kemiringan cenderung positif, karena maksimum atas sudut berderau terdorong
naik (*winner's curse*). Akibatnya kedua suku saling meniadakan sebagian.

Galat yang dilaporkan, yaitu |jumlah|, hanya berkorelasi +0,43 sampai +0,56
dengan |suku kemiringan|. Suku kemiringan itulah satu-satunya bagian yang
dapat "dilihat" σ̂.

**Mekanisme kandidat untuk kegagalan dan pembalikan** (diuji di X3):
- Pada kurva ringan, profil kemiringan datar dan banyak pasangan hampir
  seri. Sebaran cuplikan membesar karena pasangan berganti-ganti, sedangkan
  dua suku galat saling meniadakan.
- Pada kurva berat, maksimumnya tegas: sebaran kecil, tetapi galat besar
  (ρ galat–keparahan +0,24 sampai +0,52).

## Akibat untuk naskah diagnosis

1. Klaim W1 "yang tersisa adalah informasi di dalam σ̂" **dicabut**. σ̂
   informatif untuk sudut pasangan tetap. Yang gagal adalah penerusan
   informasi itu melalui **operator maksimum** sudut Cobb, yang menambah suku
   pemilihan bertanda tetap dan *winner's curse*.
2. "Argmax tidak menjelaskan" (IV-E) dan "argmax bukan sebab" (E2) harus
   ditulis ulang. Argmax di pencuplikan bukan sebab; argmax di **definisi
   target** adalah sebab.
3. Ambang ρ ≥ 0,3 diganti dengan rasio terhadap plafon kalibrasi sempurna.
4. Kontrol oracle adalah kontrol positif yang diminta penelaah. Hasilnya
   negatif untuk sudut resmi dan positif untuk sudut pasangan tetap. Itulah
   lokasi kegagalannya.
5. Batasan: X1b dirancang sesudah melihat X1, sehingga statusnya eksploratif.
   Plafon mengandaikan galat Gaussian bermean nol per citra, padahal suku
   pemilihan bias negatif, sehingga plafon untuk sudut resmi adalah
   pendekatan.
