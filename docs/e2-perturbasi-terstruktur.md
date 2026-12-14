# E2 — Perturbasi Terstruktur lawan Independen pada Dosis yang Dicocokkan

Tanggal: 2026-11-16. Menjawab M8 tinjauan 16 Nov (representasi kovarians
diagonal) dan protokol Bagian 6. Skrip `scripts/e2_perturbasi_terstruktur.py`
→ `results/e2-perturbasi-terstruktur.json`; cache dari
`scripts/e1_cache_prediksi.py`. Rancangan ditetapkan sebelum hasil dilihat dan
tertulis di kepala skrip.

## Rancangan singkat

- μ̂ dan σ̂ model **tetap**, begitu pula sudut titik dan galat. Yang berubah
  hanya **struktur** derau, pada perpindahan RMS per titik yang sama.
- Dosis per endplate di piksel asli: `d_e² = k² · rerata tr(M diag(σ̂²) Mᵀ)`
  dua titiknya, yaitu E‖Δ‖² per titik di bawah derau independen.
- Kondisi:
  - **A**: independen, jalur naskah persis.
  - **Bt**: translasi rigid endplate.
  - **Bv**: translasi rigid vertebra.
  - **C**: rotasi endplate pada titik tengahnya, panjang tetap.
  - **D**: separuh dosis rotasi, separuh translasi.
- Dua protokol:
  - **Penuh**: `g` resmi, termasuk argmax dan cabang.
  - **Tetap**: pasangan vertebra sudut utama dipilih sekali dari μ̂, lalu sudut
    antara dua vektor itu dihitung per cuplikan. Ini diagnostik yang membuang
    argmax dan cabang.
- k ∈ {0,5; 1; 2}, T = 1.000, CRN per kondisi. Bootstrap 2.000 ID citra, indeks
  sama lintas kondisi, sehingga selisih C−A dan D−A berpasangan.
- **Pemeriksaan lolos:** A dengan k = 1 mereproduksi sd_mc naskah persis di 25
  lengan-seed.
- **Koreksi selama analisis:** pada jalankan pertama, sd sudut utama di bawah
  translasi bernilai ≤ 1,2·10⁻¹², yaitu derau titik mengambang, dan ρ atas
  derau itu sempat tercetak sebagai angka (misalnya "+0,49" terhadap sudut
  acuan). Skrip kini menolkan sd < 10⁻⁹, sehingga ρ menjadi tak terdefinisi;
  JSON yang di-commit berasal dari jalankan kedua. Angka A, C, dan D tidak
  berubah.

## Hasil — lengan acuan `dasar`, k = 1

| Kondisi | ρ(sd, galat) utama | ρ tiga sudut | ρ **tetap** utama | ρ(sd, keparahan) | sd median | ≥ 89° | dosis / A |
|---|---|---|---|---|---:|---:|---:|
| A independen | −0,040 [−0,22, +0,13] | −0,040 | +0,002 [−0,16, +0,16] | −0,476 | 8,90° | 5,8% | 1,00 |
| Bt translasi endplate | tak terdefinisi (sd = 0) | −0,023 | tak terdefinisi | — | 0 | 0,4% | 1,00 |
| Bv translasi vertebra | tak terdefinisi (sd = 0) | −0,026 | tak terdefinisi | — | 0 | 0,4% | 1,00 |
| C rotasi endplate | −0,107 [−0,26, +0,06] | −0,043 | +0,034 [−0,14, +0,20] | −0,628 | 11,83° | 36,0% | 0,93 |
| D campuran | −0,038 [−0,20, +0,13] | −0,066 | +0,010 [−0,15, +0,17] | −0,526 | 10,89° | 18,0% | 0,99 |

Selisih berpasangan pada k = 1, sudut utama:

| Lengan | C − A | D − A | C − A, protokol tetap |
|---|---|---|---|
| `dasar` | −0,067 [−0,250, +0,113] | +0,001 [−0,066, +0,065] | +0,031 [−0,025, +0,091] |
| `plafon` | −0,011 [−0,167, +0,139] | −0,006 [−0,065, +0,053] | +0,022 [−0,037, +0,081] |
| `p-resnet` | +0,209 [−0,040, +0,448] | +0,060 [−0,084, +0,207] | +0,015 [−0,065, +0,090] |
| `m-dropout` | +0,001 [−0,172, +0,146] | +0,004 [−0,054, +0,060] | +0,030 [−0,043, +0,099] |
| `m-ensemble` | +0,223 [−0,212, +0,614] | −0,052 [−0,291, +0,180] | −0,011 [−0,085, +0,064] |

Kelima belas CI memuat nol.

## Empat temuan

### 1. Sudut hanya peka terhadap orientasi, dan itu terbukti persis

Translasi rigid, baik per endplate maupun per vertebra, menghasilkan sebaran
sudut utama **tepat nol** di semua lengan dan semua dosis (maks ≤ 10⁻¹²).
Separuh perpindahan di bawah derau independen, yaitu komponen sejajar endplate
dan komponen translasi bersama, sama sekali tidak sampai ke sudut utama.
Translasi hanya mengubah keputusan cabang (14–29% cuplikan pindah cabang),
sehingga memengaruhi sudut atas dan bawah. ρ tiga sudutnya tetap ≈ 0.

### 2. Struktur derau tidak memulihkan adaptivitas

Memindahkan seluruh dosis ke orientasi (C), atau separuhnya (D), tidak membuat
sebaran memeringkat galat. Semua selisih terhadap A memuat nol. Dua titik
estimasi positif (`p-resnet` +0,21 dan `m-ensemble` +0,22) muncul tepat pada
lengan dengan kejenuhan C tertinggi (52% dan 61% cuplikan ≥ 89° pada k = 1).
Di sana sebaran terpotong plafon sehingga ρ negatif-nya terdorong ke nol, dan
ini bukan adaptivitas. Di protokol tetap, selisih itu hilang (+0,015 dan
−0,011).

### 3. Argmax dan cabang juga bukan penyebabnya

Pada protokol tetap, tanpa argmax dan tanpa cabang, ρ(sd, galat) sudut utama
berada di rentang −0,04 sampai +0,15, dan semua CI memuat nol, di kelima lengan
dan semua kondisi. Artinya, sebaran sudut antara **dua vertebra yang sama**,
yang dirambatkan dari σ̂ model, tetap tidak memeringkat galat sudut itu. Hasil
ini memperkuat penolakan "branch instability" dan "arg-max near-ties" di
IV-E naskah dengan uji yang lebih langsung.

### 4. Rotasi mempertajam pembalikan lewat plafon

Karena seluruh dosisnya jatuh pada orientasi, C memberi sebaran lebih besar
dan kejenuhan lebih tinggi (`dasar` 36% lawan 5,8%). Akibatnya ρ(sd,
keparahan) lebih negatif (−0,628 lawan −0,476). Ini konsisten dengan E1:
plafon memperkuat pembalikan sebaran–keparahan, tetapi ρ terhadap galat tetap
datar.

## Batasan rancangan

- **Dosis C di bawah A pada k ≥ 1.** Untuk endplate pendek dengan σ̂ besar,
  rasio 2d²/L² dibatasi 0,95 (4.947 dari 255.000 perhitungan endplate-dosis,
  1,9%, terutama pada k = 2). Akibatnya dosis C relatif terhadap A adalah
  0,93 (`dasar`) sampai 0,75 (`p-resnet`) pada k = 1. Kalau ada bias, C
  justru mendapat dosis lebih **kecil**, padahal ia sudah menghasilkan sebaran
  lebih besar.
- Perturbasi terstruktur di sini **sintetis**, dengan besarnya diturunkan dari
  σ̂ diagonal. Hasil ini tidak menguji model yang **mempelajari** kovarians
  atau orientasi. Yang ditunjukkan hanya bahwa **mengubah struktur derau di
  atas σ̂ yang sama tidak cukup**.

## Akibat untuk naskah (W1)

1. **Penjelasan "kovarians diagonal" gugur sebagai sebab utama** pada tingkat
   yang dapat diuji tanpa melatih ulang: struktur derau, argmax, cabang, dan
   plafon sudah diuji, dan tidak satu pun memulihkan adaptivitas.
2. Bersama E1, yang tersisa adalah **isi informasi σ̂ itu sendiri**. Ia
   memeringkat galat landmark secara lemah (Tabel X, 1a: +0,27), tetapi
   besarannya per citra tidak membawa informasi tentang galat sudut, bahkan
   ketika pasangan vertebra dan rumus dibuat tetap. Sebarannya didominasi
   keparahan (ρ negatif), sedangkan galat naik bersama keparahan.
3. Butir batasan "Diagonal covariance" di Diskusi boleh diperbarui: struktur
   derau sintetis tidak mengubah hasil, sedangkan kovarians yang dipelajari
   tetap pertanyaan terbuka.
4. Temuan 1 (invariansi translasi) adalah kalimat metodologis yang berguna:
   hanya komponen orientasi dari σ̂ yang relevan bagi sudut.
