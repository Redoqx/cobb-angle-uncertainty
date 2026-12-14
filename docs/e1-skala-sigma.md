# E1 — Penskalaan σ̂ Terkendali pada Prediksi Landmark yang Tetap

Tanggal: 2026-11-16. Menjawab M2–M3 tinjauan 16 Nov, dan merupakan Gate C
roadmap. Skrip `scripts/e1_skala_sigma.py` → `results/e1-skala-sigma.json`;
cache dari `scripts/e1_cache_prediksi.py`. Rancangan ditetapkan sebelum hasil
dilihat dan tertulis di kepala skrip.

## Rancangan singkat

- $P^{(t)} = \hat\mu + k\,\hat\sigma \odot \varepsilon^{(t)}$ di ruang kanvas,
  jalur yang sama dengan `cuplik_sudut` naskah. μ̂, σ̂, dan galat sudut titik
  tetap; hanya `k` yang berubah.
- $k \in \{0{,}25;\ 0{,}5;\ 0{,}75;\ 1;\ 1{,}25;\ 1{,}5;\ 2\}$, T = 1.000 cuplikan.
- *Common random numbers*: ε identik di semua `k`. **Pemeriksaan lolos:**
  `k = 1` mereproduksi `sd_mc` naskah persis di 25 lengan-seed. Cache juga
  mereproduksi sudut titik naskah persis.
- Dari cuplikan yang **sama** dihitung sudut resmi (dijepit) dan sudut tanpa
  batas.
- CI persentil 95% dari bootstrap 2.000 replikasi atas ID citra.

## Hasil — lengan acuan `dasar` (hetero, 5 seed)

| k | ρ(sd, galat) resmi | ρ(sd, galat) tanpa batas | ρ(sd, keparahan) resmi | ρ(sd, keparahan) tanpa batas | cuplikan ≥ 89° |
|---:|---|---|---|---|---:|
| 0,25 | −0,092 [−0,248, +0,081] | −0,092 | −0,305 [−0,490, −0,109] | −0,297 [−0,488, −0,092] | 0,6% |
| 0,50 | −0,077 | −0,083 | −0,345 | −0,320 | 1,7% |
| 0,75 | −0,053 | −0,076 | −0,394 | −0,311 | 3,2% |
| **1,00** | **−0,040 [−0,216, +0,132]** | **−0,072** | **−0,476 [−0,634, −0,286]** | **−0,307 [−0,499, −0,090]** | **5,8%** |
| 1,25 | −0,063 | −0,081 | −0,564 | −0,300 | 9,8% |
| 1,50 | −0,066 | −0,082 | −0,629 | −0,277 | 15,2% |
| 2,00 | −0,072 | −0,078 | −0,605 | −0,206 | 29,5% |

Keparahan = sudut acuan utama. Galat sudut utama berkorelasi **positif** dengan
keparahan (ρ = +0,243 ± 0,121), jadi premis pembatalan di naskah terkonfirmasi:
sebaran turun dan galat naik bersama keparahan, sehingga keduanya saling
meniadakan.

Lengan pembanding (`plafon`, `p-resnet`, `m-ensemble`, `m-dropout`) ada di
JSON. Polanya sama, dengan dua pengecualian yang dicatat di bawah.

## Tiga temuan

### 1. Kegagalan adaptivitas TIDAK bergantung pada plafon

ρ(sd, galat) sudut utama datar di sepanjang `k` (−0,09 sampai −0,04). Nilainya
**sama** antara sudut resmi dan sudut tanpa batas, dan tidak pernah mendekati
+0,3, termasuk pada `k = 0,25` ketika hanya 0,6% cuplikan menyentuh plafon.
Membuang batas tidak memulihkan adaptivitas, dan begitu pula menjauhkan
pencuplikan dari plafon. Polanya sama di kelima lengan.

### 2. Pembalikan sebaran–keparahan punya dua komponen

- **Komponen bebas-plafon ≈ −0,30.** Pada sudut tanpa batas, ρ(sd, keparahan)
  sekitar −0,30 dan datar di sepanjang `k`. CI-nya tidak memuat nol, dan ia
  sudah ada pada `k = 0,25`. Hal yang sama terlihat di `p-resnet` (−0,33) dan
  `m-ensemble` (−0,33), tetapi **tidak** di `m-dropout` (−0,01). Jadi komponen
  ini bergantung pada sumber σ̂, bukan pada rumus sudut. Penyebabnya tidak diuji
  di sini.
- **Komponen terikat-plafon.** Komponen ini tumbuh bersama `k` dan fraksi
  plafon. Pada `k = 1` ia menambah −0,17 (resmi −0,476 lawan tanpa batas
  −0,307); pada `k = 1,5` ia menambah −0,35. Ini **konsisten dengan** peran
  geometri berbatas, sesuai Gate C.

Pada titik kerja model (`k = 1`), kira-kira dua pertiga pembalikan bebas
plafon dan sepertiganya terikat plafon.

### 3. Pencuplikan model sendiri jauh dari rezim jenuh

Pada `k = 1`, hanya **5,8%** cuplikan `dasar` yang ≥ 89°, dan hanya 9 dari 50
citra yang jenuh pada ≥ 5% cuplikannya. Abstrak dan IV-E menulis bahwa "at this
landmark error every test image saturates against that bound" (40,9–95,3%
cuplikan). Itu benar untuk **simulasi pada amplitudo galat landmark**, tetapi
**bukan** untuk pencuplikan dari σ̂ model sendiri.

Besarannya diukur dalam piksel asli (lima seed `dasar`, 250 citra-seed):

| Besaran | Median | IQR |
|---|---:|---|
| Norma σ̂ 2D per landmark | 30,2 px (≈ 21 px per sumbu) | 23,5–38,0 |
| Galat landmark per citra (jarak Euclides rerata) | 49,8 px | 33,3–77,3 |

σ̂ kira-kira setengah dari galat, jadi bedanya bukan sebesar yang semula
diduga. Penyebab utama kesenjangan kejenuhan ada di simulasinya: derau
**60 px per sumbu**, sekitar 2,8 kali σ̂ per sumbu model (≈ 21 px), dan
setara perpindahan Euclides rerata ≈ 60·√(π/2) ≈ 75 px. Pencuplikan model berada di sekitar
`k = 1`, sedangkan simulasi pada "galat model" setara dengan `k` di atas 2.

**Catatan satuan untuk W1.** "Galat landmark 60,60 px" di naskah adalah jarak
Euclides rerata, sedangkan derau simulasi Tabel XII adalah simpangan baku
**per koordinat**. Derau per sumbu yang setara dengan galat Euclides 60,60 px
adalah ≈ 60,60 / √(π/2) ≈ 48 px. Di antara 40 dan 50 px, Tabel XII masih
memberi pembalikan kuat (ρ −0,75 sampai −0,62), jadi kesimpulan kualitatif
simulasinya tidak berubah. Tetapi kalimat "at the heteroscedastic model's
60.60 px, every test image saturates" menyamakan dua besaran yang berbeda.

## Akibat untuk naskah (diserahkan ke W1, belum disunting)

1. **Rantai sebab "jepitan membalik sinyal → komposisi gagal" tidak ditopang
   untuk ketidakpastian model sendiri.** Adaptivitas tetap nol tanpa batas dan
   tanpa kejenuhan. Yang ditopang lebih sempit: plafon **memperkuat**
   pembalikan sebaran–keparahan, dan efek itu membesar ketika pencuplikan
   mendekati plafon.
2. Kalimat abstrak "at this landmark error every test image saturates" perlu
   dipisahkan dengan jelas dari pencuplikan model. Pada σ̂ model, kejenuhannya
   5,8%.
3. Simulasi IV-E (landmark acuan + derau sebesar galat) dan E1 (μ̂ model + σ̂
   model) menjawab pertanyaan yang **berbeda**. Yang pertama: apa yang terjadi
   bila ketidakpastian dirambatkan pada amplitudo galat yang sebenarnya. Yang
   kedua: apa yang terjadi pada ketidakpastian yang model laporkan. Naskah
   saat ini menyambungkan keduanya seolah satu.
4. Tafsiran yang konsisten dengan seluruh data: sebaran yang dirambatkan dari
   σ̂ model **tidak memeringkat galat sudut pada skala mana pun**. ρ(sd, galat)
   ≈ 0 pada semua `k`, dengan maupun tanpa batas, dan E3 menunjukkan ketiga
   sumber σ̂ gagal sama. Kalau pencuplikan diperbesar mendekati amplitudo galat
   yang sebenarnya, plafon makin mendominasi dan pembalikan menguat. Jadi
   kejenuhan adalah **hambatan kedua** yang menunggu di amplitudo galat, bukan
   sebab kegagalan yang terukur pada ketidakpastian yang dilaporkan model.
5. Konversi satuan galat Euclides ke simpangan baku per sumbu (lihat temuan 3)
   perlu dibereskan di IV-E dan di `tab:dose-arms`.

## Catatan pinggir

- **Sudut bawah** (lanjutan E3): pada `p-resnet` ρ(sd, galat) +0,26 sampai +0,31
  dengan CI tidak memuat nol untuk `k ≤ 1,5`; pada `dasar` hanya +0,02 sampai
  +0,10. Sinyal sudut bawah bergantung lengan.
- Komposisi rantai Tabel X baris 3 (σ̂ delapan landmark ujung) belum
  di-bootstrap. Ia butuh landmark acuan untuk memilih vertebra ujung, dan itu
  sengaja tidak disimpan di cache.
