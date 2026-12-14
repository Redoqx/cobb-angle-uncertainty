# X4 — Ukuran Keadaptifan pada 150 Citra yang Tidak Dilatih

Tanggal: 2026-11-17. Skrip `scripts/x4_ulang_n150.py` →
`results/x4-ulang-n150.json`.

Korelasi peringkat tidak membutuhkan pemisahan kalibrasi dan uji. Karena itu
100 citra kalibrasi (yang tidak pernah dipakai melatih) digabung dengan 50
citra uji. Hasilnya diberi plafon kalibrasi sempurna (X1b).

Pemeriksaan: sd_mc set uji sama persis dengan naskah. Hanya lima lengan Linux
yang bercache yang dihitung; bobot Windows `seed*` tidak tersedia lagi
(manifest).

## Sudut utama: kegagalan menjadi lebih tegas

| Lengan | ρ uji (n=50) | ρ gabung (n=150) | plafon | rasio | ρ(sd, keparahan) |
|---|---|---|---|---|---|
| `dasar` | −0,040 [−0,22, +0,12] | **−0,103 [−0,20, −0,01]** | +0,31 | −0,34 | −0,506 |
| `plafon` | −0,021 | −0,054 [−0,15, +0,04] | +0,34 | −0,16 | −0,446 |
| `p-resnet` | −0,216 | **−0,186 [−0,28, −0,09]** | +0,31 | −0,60 | −0,605 |
| `m-dropout` | −0,034 | −0,018 [−0,13, +0,08] | +0,20 | −0,09 | −0,120 |
| `m-ensemble` | −0,219 | **−0,252 [−0,39, −0,10]** | +0,25 | −0,99 | −0,632 |

Pada n = 150, CI tiga lengan berada **di bawah nol**. Sebaran sudut utama
memeringkat galat secara **terbalik**, bukan sekadar tidak memeringkat.
Batas atas CI semua lengan (+0,04 sampai +0,08) jauh di bawah plafon. Lebar CI
menyempit dari ≈ 0,34 ke ≈ 0,19, sesuai harapan √3.

## Sudut atas, bawah, dan rerata tiga

| Lengan | atas, gabung | bawah, gabung | rasio bawah / plafon | tiga, gabung |
|---|---|---|---|---|
| `dasar` | +0,044 | **+0,110 [+0,01, +0,20]** | 0,41 | +0,016 |
| `plafon` | +0,054 | **+0,168 [+0,06, +0,27]** | 0,57 | +0,071 |
| `p-resnet` | **+0,142 [+0,03, +0,25]** | **+0,261 [+0,17, +0,35]** | 0,92 | +0,086 |
| `m-dropout` | +0,051 | **+0,181 [+0,07, +0,28]** | 0,62 | +0,107 |
| `m-ensemble` | −0,094 | +0,014 | 0,06 | **−0,154 [−0,30, −0,00]** |

**Sudut bawah adaptif lemah tetapi nyata di empat dari lima lengan.** Ini
merevisi catatan naskah: sudut bawah `dasar` +0,209 pada mesin Windows "tidak
direplikasi" (+0,024 pada n = 50). Pada n = 150, nilainya di Linux +0,110
dengan CI di atas nol.

**Penjelasan per cabang tidak didukung (eksploratif).** Dugaan awalnya: pada
cabang C, sudut bawah tidak melewati maksimum kedua, sehingga lebih
informatif. Ternyata ρ bawah justru lebih tinggi pada cabang S (+0,03 sampai
+0,29, n ≈ 125) daripada cabang C (−0,10 sampai +0,11, n ≈ 23). Cabang C
terlalu kecil untuk ditafsirkan. Kemungkinan lain yang **belum diuji**: pada
cabang S, sudut bawah adalah maksimum atas segmen yang lebih pendek, sehingga
persaingannya lebih sedikit dari 136 pasangan.

## Akibat untuk naskah diagnosis

1. Laporkan ρ pada n = 150 sebagai angka utama, dengan n = 50 sebagai
   pembanding naskah lama. Klaim "ρ negatif" untuk sudut utama kini didukung
   CI di tiga lengan.
2. Laporkan ρ / plafon, bukan ρ ≥ 0,3.
3. Sudut bawah perlu kalimat jujur: keadaptifan lemah ada pada sudut dengan
   persaingan lebih sedikit, sesuai arah mekanisme operator maksimum, tetapi
   uji per cabang tidak mengonfirmasinya. Ini terbuka.
4. Conformal (cakupan dan lebar) tetap memakai pemisahan 100/50. Angka E4
   tidak berubah.
