# E0 — Audit Geometri Sudut Cobb dan Definisi Plafon 90°

Tanggal: 2026-11-16. Menjawab keberatan **M1** di
[`tinjauan-sejawat-2026-11-16.md`](tinjauan-sejawat-2026-11-16.md) dan di
[`../review/review_kritis_paper_cobb_angle.md`](../review/review_kritis_paper_cobb_angle.md),
serta Gate A roadmap
([`../review/roadmap_revisi_paper_cobb_angle_16-29_nov_2026.md`](../review/roadmap_revisi_paper_cobb_angle_16-29_nov_2026.md)).
Bobot, data, dan revisi kode tercatat di [`manifest.md`](manifest.md).

## Putusan Gate A

**Lolos dengan koreksi.** Kode yang menghasilkan semua angka naskah setia pada
kode evaluasi resmi dan memang menjepit sudut di 90°. Yang salah adalah
**Persamaan (1) dan dua kalimat penjelas di naskah**, bukan hasil
eksperimennya. Analisis kausal di Bagian IV-E tidak perlu dihentikan atau
dihitung ulang.

## 1. Apa yang ditemukan

Persamaan (1) naskah menulis $\arccos(|u^\top w| / \|u\|\|w\|)$, yaitu
**nilai mutlak** kosinus. Kode tidak melakukannya. Di `src/geometry/cobb.py:122`
dan `src/geometry/cobb_batch.py:92`:

```python
cosine = np.clip(np.nan_to_num(dot / mod_v, nan=1.0), 0.0, 1.0)
```

Kosinusnya **bertanda**, lalu dijepit ke $[0, 1]$. Vektor sumbu tiap vertebra
selalu ditarik dari titik tengah sisi kiri ke sisi kanan (`right_mid - left_mid`),
jadi kosinusnya positif selama dua vertebra berselisih kurang dari 90°.

Kedua rumus sama sampai 90°, lalu berpisah:

| Selisih kemiringan | Kode (jepit) | Persamaan (1) lama (mutlak) |
|---:|---:|---:|
| 89° | 89° | 89° |
| 91° | **90°** | **89°** |
| 120° | **90°** | **60°** |
| 180° | **90°** | **0°** |

Bedanya bukan teknis. Dengan jepitan, cuplikan yang melewati 90° **menumpuk
tepat di 90,0°** (massa titik). Dengan nilai mutlak, cuplikan itu **terlipat
balik** ke bawah 90° dan tidak menumpuk. Seluruh narasi kejenuhan di IV-E
bergantung pada perilaku yang pertama, dan kode memang berperilaku begitu.

Ini konsisten dengan temuan 15 Nov
([`tinjauan-kebaruan-2026-11-09.md`](tinjauan-kebaruan-2026-11-09.md) §11.1):
skrip tinjauan `uji_plafon.py` yang *melipat* tidak mereproduksi naskah,
sedangkan `cobb_angles_batch` yang *menjepit* mereproduksi angkanya persis.
Kesetiaan `cobb.py` pada kode resmi AASCE sudah diukur sebelumnya: MAE 0,218°
atas 481 citra, median 0,002°, 95,8% dalam 0,01°
([`panduan-penulisan-naskah.md`](panduan-penulisan-naskah.md) §3.1).

## 2. Definisi operasional "mencapai plafon"

Di kode: fraksi cuplikan **≥ 89°** (`scripts/mekanisme_pembalikan.py:136`
memakai `> 89.0`; `uji_skala_derau.py`, `uji_kekukuhan.py`, dan `uji_plafon.py`
memakai `>= 89.0`, yang setara karena tidak ada massa tepat di 89°).
Satu-satunya pengecualian, `figures_kualitatif.py:157` (`>= 89.5`), hanya
dipakai untuk memilih contoh gambar, bukan untuk angka mana pun di naskah.
Sebelum audit ini, definisi itu tidak tertulis di naskah.

### Kepekaan terhadap toleransi

`scripts/e0_toleransi_plafon.py` → `results/e0-toleransi-plafon.json`.
Rancangannya sama persis dengan Tabel XII (seed 20261102, 400 cuplikan, 50
citra uji, derau px tetap), dan **ρ Tabel XII tereproduksi persis** di ketujuh
amplitudo. Ambang ditetapkan sebelum hasil dilihat.

| Derau | ρ | Tepat 90,0° | ≥ 89,9° | ≥ 89,5° | **≥ 89°** | ≥ 88° | ≥ 85° |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 px | −0,044 | 0,1% | 0,1% | 0,1% | 0,1% | 0,2% | 0,7% |
| 20 px | −0,231 | 1,5% | 1,5% | 1,6% | 1,7% | 2,0% | 2,9% |
| 30 px | −0,424 | 7,2% | 7,2% | 7,4% | 7,7% | 8,3% | 10,3% |
| 40 px | −0,749 | 22,2% | 22,3% | 22,7% | 23,3% | 24,5% | 28,4% |
| 50 px | −0,622 | 44,9% | 45,1% | 45,7% | 46,5% | 48,1% | 52,9% |
| 60 px | −0,344 | 67,8% | 68,0% | 68,5% | 69,2% | 70,5% | 74,6% |
| 80 px | −0,137 | 91,3% | 91,4% | 91,6% | 91,9% | 92,3% | 93,8% |

Mulai 40 px ke atas, **95–99% massa "di plafon" berada tepat di 90,0°**, dan
tidak satu cuplikan pun melewati 90,000000°. Jadi keberatan reviewer bahwa
"pada distribusi kontinu peluang tepat 90° kecil" tidak berlaku di sini:
penjepitan menciptakan massa titik. Kolom ≥ 89° identik dengan kolom "At
ceiling" Tabel XII.

Jumlah citra yang cuplikannya di plafon kurang dari 5% juga hampir tidak
berubah antar-ambang (30 px: 37 pada "tepat 90", 35 pada ≥ 89°, 30 pada ≥ 85°).
Angka "37 citra" di IV-E berasal dari rancangan lain (derau diskalakan,
`uji_kekukuhan.py`) dan **tidak boleh** dicocokkan dengan baris ini.

## 3. Uji unit kasus tepi

`scripts/e0_uji_geometri.py`, semua lulus. Empat uji diri `cobb.py` juga lulus.

| Kasus | Hasil | Catatan |
|---|---|---|
| Selisih 0/45/89/90/91/120/180° | skalar = rumus jepit = batch | sampai 1e-9° |
| Selisih 120° | jepit 90°, mutlak 60° | membuktikan kedua rumus berbeda |
| Selisih 180° (kiri-kanan tertukar) | **90°** | nilai mutlak akan memberi 0°. Kode resmi bergantung pada urutan titik yang konsisten; inilah alasan `reorder_kordon_to_aasce` wajib |
| Vertebra degenerat (4 titik berimpit) | diperlakukan **sejajar** dengan semua vertebra lain | `nan_to_num(nan=1.0)` → kosinus 1 → 0°. Tanpa galat, tanpa peringatan. Kebijakan kode resmi, dipertahankan demi kesetaraan |
| float32 lawan float64 | selisih < 2·10⁻⁵° | fungsi mengubah masukan ke float64 |

## 4. Koreksi di naskah

Semuanya ditandai `\hijau{...}` (sorotan hijau, mode draf saja) di keempat
berkas section dan disalin ke `paper-access/`. Makro baru `\hijau` dan
`\hijautanda` ada di `paper/main.tex`, `paper/main-id.tex`, dan
`paper-access/preamble.tex`.

| Tempat | Sebelum | Sesudah |
|---|---|---|
| Pers. (1), `01-introduction.tex` / `01-pendahuluan.tex` | $\arccos(\lvert u^\top w\rvert / \ldots)$, "taking the absolute value makes the result independent of which way…" | $\arccos(\operatorname{clip}_{[0,1]}(u^\top w / \ldots))$; arah vektor kiri→kanan; penjepitan bukan sekadar pengaman numerik, ia menetapkan plafon yang bisa dicapai dan ditempati; rujukan ke kode resmi (`wang2021aasce`) dan ke IV-E |
| IV-E kendali kedua, `04-results.tex` / `04-hasil.tex` | "clips the cosine to $[0,1]$" tanpa definisi | + kelebihan menumpuk di batas; definisi ≥ 89°; bukti kepekaan 22,2% lawan 23,3% di 40 px |
| IV-E, sumber pelipatan di 0° | "the fold at $0^\circ$ produced by taking the absolute cosine" | pelipatan muncul karena sudut antar-garis tidak bertanda, sehingga derau di sekitar tulang lurus hanya bisa menaikkannya |
| Catatan Tabel XII | "fraction of samples reaching the 90° bound" | + "(at or above 89°; from 40 px upward at least 95% of them sit at exactly 90.0°)" |

Pemeriksaan sesudah koreksi: kedua naskah terkompilasi tanpa galat dan tanpa
overfull baru; `check_paper`, `check_notation`, `check_section2` bersih;
`check_sejalan` 70/70 lolos; `make diff-prosa` identik. Peringatan "page 15
contains only floats" dan dua overfull 9,27 pt di `\maketitle` versi Access
sudah ada sebelum koreksi.

## 5. Yang sengaja tidak diubah, dan diserahkan ke W1

1. **"The mechanism acts at both ends of the bounded range."** Pelipatan di 0°
   bukan milik jepitan: sudut tanpa batas yang dipakai sebagai kendali
   ($\max|\alpha_i - \alpha_j|$) juga terlipat di 0°. Kendali tanpa batas
   karena itu menyingkirkan plafon 90° tetapi **mempertahankan** lipatan 0°.
   Kalimat IV-E sudah tidak lagi menyebut nilai mutlak, tetapi apakah efek di
   ujung 0° boleh disebut bagian dari "bounded range" perlu dinilai saat klaim
   kausal ditulis ulang.
2. **Kebijakan vertebra degenerat** tidak disebut di naskah. Untuk landmark
   dugaan, panjang endplate tepat nol praktis tidak terjadi, jadi ini catatan
   reprodusibilitas, bukan klaim.
3. Abstrak, Pendahuluan baris 276, Data, Diskusi, dan Kesimpulan menyebut
   "clipping the cosine confines every angle to $[0^\circ, 90^\circ]$". Itu
   **benar** terhadap kode dan dibiarkan.

## 6. Cara memeriksa ulang

```bash
conda run -n skoliosis python -I -m src.geometry.cobb            # 4 uji diri
conda run -n skoliosis python -I scripts/e0_uji_geometri.py      # kasus tepi
conda run -n skoliosis python -I scripts/e0_toleransi_plafon.py  # kepekaan toleransi
```
