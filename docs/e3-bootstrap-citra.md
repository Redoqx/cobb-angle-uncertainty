# E3 — Bootstrap Berbasis Identitas Citra

Tanggal: 2026-11-16. Menjawab **M4** tinjauan 16 Nov (50 citra × 5 seed bukan
250 pengamatan bebas) dan Gate B roadmap. Skrip
`scripts/e3_bootstrap_citra.py` → `results/e3-bootstrap.json`. Rancangan
ditetapkan sebelum hasil dilihat dan tertulis di kepala skrip.

## Rancangan singkat

- **T** = rerata ρ Spearman antar 5 seed (bukan ρ gabungan 250 pasangan).
- Bootstrap 5.000 replikasi mencuplik ulang **ID citra**. Indeksnya sama untuk
  semua seed dan semua lengan, jadi selisih antar-lengan berpasangan. CI
  persentil 95%.
- Empat varian: **utama** (statistik IV-D naskah), atas, bawah, dan tiga
  (rerata tiga sudut).
- Patokan baca ρ = +0,3 (korelasi sedang). Ini bukan margin kesetaraan.
- Pemeriksaan bawaan lolos: ρ yang dihitung ulang dari `per_citra` sama persis
  dengan `korelasi.*` di JSON.

## Hasil utama: sudut utama (statistik naskah)

| Lengan | T | CI 95% | LOO | Gabungan 250: ρ (p naif) → CI citra |
|---|---:|---|---|---|
| **Windows hetero** (naskah) | −0,044 | [−0,198, +0,101] | [−0,064, −0,009] | −0,001 (p = 0,98) → [−0,145, +0,142] |
| Windows dropout | +0,044 | [−0,173, +0,252] | [+0,008, +0,097] | +0,054 (0,40) → [−0,149, +0,247] |
| Windows ensemble | +0,027 | [−0,227, +0,280] | [−0,011, +0,076] | +0,027 (0,67) → [−0,225, +0,276] |
| Linux hetero (`dasar`) | −0,040 | [−0,212, +0,128] | [−0,071, −0,006] | −0,018 (0,78) → [−0,161, +0,121] |
| Linux dropout | −0,034 | [−0,223, +0,150] | [−0,058, +0,015] | −0,051 (0,42) → [−0,233, +0,128] |
| Linux ensemble | −0,219 | [−0,482, +0,086] | [−0,270, −0,173] | −0,219 (0,00) → [−0,482, +0,086] |
| `plafon` | −0,022 | [−0,175, +0,123] | | |
| `p-resnet` | **−0,216** | **[−0,385, −0,018]** | | |

**Gate B:** pada semua lengan, CI 95% **tidak memuat ρ = +0,3**. Batas atas CI
lengan naskah adalah +0,10. Jadi data ini lebih kuat daripada sekadar "tidak
signifikan": pada set uji ini, adaptivitas sedang (ρ ≥ 0,3) dapat
**dikesampingkan**. Yang tetap tidak boleh ditulis: "terbukti tidak adaptif"
secara umum.

**Selisih antar-metode:** keenam selisih berpasangan (hetero/dropout/ensemble,
dua himpunan) memuat nol untuk sudut utama. Ketiga sumber ketidakpastian tidak
dapat dibedakan satu sama lain, sesuai klaim naskah bahwa ketiganya gagal
serupa.

**p naif terlalu optimistis untuk ensemble Linux.** ρ gabungan −0,219
memberi p naif ≈ 0,0005 (n = 250), tetapi CI bootstrap-citranya
[−0,482, +0,086] memuat nol. Kelima baris ensemble berbagi empat anggota,
jadi n efektifnya 50 citra, bukan 250.

## Temuan yang tidak diduga: sudut bawah

| Lengan | T sudut bawah | CI 95% |
|---|---:|---|
| Windows hetero (naskah) | **+0,209** | **[+0,027, +0,369]** |
| Windows dropout | +0,145 | [−0,022, +0,302] |
| Linux hetero (`dasar`) | +0,024 | [−0,129, +0,170] |
| Linux dropout | +0,172 | [−0,028, +0,357] |
| `p-resnet` | **+0,277** | **[+0,110, +0,421]** |
| `plafon` | +0,097 | [−0,075, +0,254] |

Pada lengan naskah, ketidakpastian sudut bawah memeringkat galatnya secara
lemah, dan CI-nya tidak memuat nol. Naskah hanya melaporkan sudut utama, dan
kalimat "indistinguishable from zero for every configuration" benar untuk
sudut utama saja.

Tiga hal membatasi tafsirnya. Ketiganya wajib ikut ditulis bila temuan ini
masuk naskah:

1. **Tidak direplikasi di lengan acuan Linux** (`dasar`: +0,024), padahal
   konfigurasinya sama. Selisih lintas-mesin sebesar ini juga terlihat di
   tempat lain (`temuan-eksperimen.md` Bagian 1).
2. **Perbandingan ganda.** Ada 4 varian × 8 lengan. Satu atau dua CI yang
   tidak memuat nol dapat muncul kebetulan.
3. Arahnya konsisten positif di 5 dari 6 lengan non-ensemble. Itu petunjuk,
   bukan bukti.

Implikasinya untuk W1: ini menyentuh klaim "the intervals do not adapt".
Rumusan yang aman: "ketidakpastian tidak memeringkat galat **sudut utama**;
untuk sudut bawah ada sinyal lemah yang tidak stabil antar-lingkungan".

## Belum tercakup

- **Komposisi rantai** (Tabel X baris 3, ρ = −0,004) memakai σ̂ delapan landmark
  ujung, yang tidak ada di JSON. Ia akan dihitung dari cache E1
  (`results/e1-cache/`).
- Lengan anotasi terkurasi (`kurasi`, `m-kurasi`) tidak dimasukkan, karena
  acuannya berbeda.
