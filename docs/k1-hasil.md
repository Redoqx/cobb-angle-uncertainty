# K1/K2b/K1c — Hasil Konfirmatori per Pasien (2026-11-30)

Protokol: `docs/k1-protokol-konfirmatori.md` (cd2d305, sebelum pelatihan). Kode
analisis: 93e6871 (sebelum jaringan pertama selesai). Hasil mentah: c8c07a2.
60 jaringan, 478 citra uji, 219 kelompok pasien, 25 uji, Holm.

| Hipotesis | Lolos | Catatan |
|---|---|---|
| H1 rho resmi < tolok ukur | 5/5 | rho -0,05..+0,04; tolok ukur 0,16..0,29 |
| H2 pasangan tetap > resmi | 3/5 | dasar, plafon, resnet; semua taksiran positif |
| H3 sebaran turun dg keparahan | 3/5 | dasar, resnet, ensemble |
| H4 konstan lebih sempit (90%) | 0/5 | +0,4..+5,8 derajat, semua CI simultan memuat 0 |
| H5 sudut prediksi memeringkat | 1/5 | plafon saja (p = 0,045) |

Dibantah atau ditarik dibanding X1-X5: lebar keparahan = konstan (lebih lebar
3,9..6,4; ekuivalensi 5 derajat gagal semua), "maksimum menghapus informasi" (K2b:
+0,14..+0,47 bila hukum benar), "derau konstan saja sudah membalik" (K1c), "oracle
menuntaskan" (oracle lemah pada pasangan tetap juga).

Bertahan: interval mencapai cakupan tetapi tidak adaptif. Sebab yang didukung
sebagian: hukum derau salah (bias, dependensi); donor terskala hanya +0,03..+0,09.
Sisa penyebab TIDAK teridentifikasi.

K1c (sesudah K1 terlihat, eksploratif): sebaran pada derau konstan naik dengan
keparahan pada dosis kecil; pembalikan berasal dari alokasi sigma-hat dan batas 90.
Plafon: prediksi kalibrasi tepat di 90 derajat -> sebaran ~0,4, galat 20..30 ->
kuantil dan CI meledak.

Penyimpangan dari protokol: skor deviasi ditambahkan (di kode yang di-commit);
satu bobot pasien untuk kedua peran antarlipatan; sensitivitas tolok ukur lewat
galat landmark simulasi. Kontras berpasangan (`k1_selisih.py`) sesudah K1 terlihat.

Berkas: results/k1-konfirmatori.json, k1-selisih.json, k2b-lipatan.json,
k1c-dosis.json. Tabel/figur: scripts/k1_naskah.py. Cek: scripts/k1_cek_naskah.py.

## Revisi 2 (2026-12-01, pasca-hoc)

Audit (`scripts/k1_duplikat.py`): 19 pasang radiograf sama dengan nomor berbeda (>= 186
inlier; berikutnya 74); 33/478 citra uji punya salinan di data latih; kelompok bertaut
46/52/59 citra uji (ambang 100/20/12). Nomor berkas BUKAN identitas pasien; split lama
bocor sekurang-kurangnya 64/100 dan 31/50. Selisih label pada radiograf yang sama: median
2,0, maks 10,2 derajat.

Tanpa citra bertaut (`scripts/k1_sensitivitas.py`): H2 3/5, H3 3/5, H4 0/5 tidak berubah;
H1 5/5 (4/5 pada ambang 12, ensemble p = 0,098); H5 0/5 pada ambang 20 dan 12. Bias kurva
berat -10,6..-6,9 (semula -9,2..-5,8). Kebenaran-diketahui dengan benih dan donor terpisah:
+0,10..+0,48 (`scripts/k2c_benih.py`). Interval dipotong [0, 90]: batas atas <= 60,8.
