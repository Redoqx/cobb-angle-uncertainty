# X3 — Mekanisme Pembalikan Sebaran terhadap Keparahan

Tanggal: 2026-11-17.

Skrip dan keluaran:
- `scripts/x3_mekanisme_pembalikan.py` → `results/x3-mekanisme-pembalikan.json`.
  Rancangan ditetapkan sebelum X3 dilihat.
- `scripts/x3b_seleksi_derau.py` → `results/x3b-seleksi-derau.json`.
  **Eksploratif**: dirancang sesudah X3 dilihat.

Pemeriksaan: sd_mc set uji mereproduksi naskah (selisih maksimum 1·10⁻¹³).

## Hasil utama (subset gabung, n = 150)

ρ terhadap sudut acuan (keparahan):

| Ukuran | `dasar` | `plafon` | `p-resnet` | `m-dropout` | `m-ensemble` |
|---|---|---|---|---|---|
| sd_mc (resmi) | **−0,506** | −0,446 | −0,605 | −0,120 | −0,632 |
| sd tanpa batas | −0,380 | −0,335 | −0,370 | −0,069 | −0,374 |
| sd pasangan tetap (cuplikan) | −0,007 | −0,127 | +0,179 | −0,102 | +0,286 |
| sd pasangan tetap (delta) | −0,219 | −0,252 | −0,040 | −0,172 | −0,165 |
| laju ganti pasangan | −0,724 | −0,707 | −0,723 | −0,734 | −0,759 |
| n pasangan hampir seri | −0,769 | −0,763 | −0,765 | −0,715 | −0,847 |
| inflasi (rerata cuplikan − titik) | −0,710 | −0,661 | −0,668 | −0,672 | −0,749 |
| τ rerata (σ̂ tegak lurus / L) | −0,097 | −0,091 | +0,004 | +0,053 | −0,083 |
| galat sudut | +0,283 | +0,241 | +0,279 | +0,301 | +0,462 |

Tertil keparahan, `dasar` (gabung):

| Tertil | sd_mc | sd pasangan tetap | laju ganti | pasangan hampir seri (dari 136) | inflasi | galat |
|---|---|---|---|---|---|---|
| ringan | 10,6° | 11,1° | 95% | 78 | +24,3° | 5,0° |
| sedang | 9,3° | 10,9° | 91% | 30 | +18,2° | 6,5° |
| berat | 7,5° | 10,7° | 85% | 16 | +11,7° | 9,8° |

## Lima temuan

1. **Pembalikan bukan sifat σ̂, dan bukan geometri satu pasangan.**
   - τ rerata tidak berubah dengan keparahan (−0,10 sampai +0,05).
   - Sebaran pasangan tetap tidak berbalik (−0,13 sampai +0,29).
   - Pembalikan baru muncul ketika target menjadi **maksimum atas 136
     pasangan**. Ini cocok dengan varian "konstan" X1: σ yang sama untuk semua
     citra pun berbalik.
2. **Hipotesis "celah" yang ditetapkan di awal tidak didukung.** ρ parsial
   (sd_mc, keparahan | z_celah) hampir sama dengan ρ mentah (−0,48 lawan
   −0,51). Celah antara pasangan terbesar dan kedua terbesar terlalu kecil di
   semua citra (z 0,03–0,22 sd) untuk membedakan apa pun.
3. **Laju ganti pasangan menjelaskan sebagian besar pembalikan.**
   - sd_mc ~ laju ganti: +0,55 sampai +0,69.
   - ρ parsial (sd_mc, keparahan | laju ganti):
     - `dasar` −0,51 → −0,19
     - `plafon` −0,45 → −0,06
     - `p-resnet` −0,61 → −0,22
     - `m-ensemble` −0,63 → −0,28
   - Sisanya sebagian adalah batas 90° (sd tanpa batas −0,34 sampai −0,38).
4. **Pada kurva ringan, maksimum cuplikan dikuasai vertebra yang paling tidak
   pasti (X3b, eksploratif).**
   - Pada tertil ringan, 47–77% cuplikan memilih pasangan yang memuat salah
     satu dari tiga vertebra dengan τ terbesar. Peluang acaknya 33%. Pada
     tertil berat angkanya 11–50%.
   - τ pasangan terpilih rata-rata 1,1–3,0 kali τ pasangan μ̂ pada kurva
     ringan, dan 1,05–2,2 kali pada kurva berat (`m-dropout` terendah).
   - Profil kemiringan yang datar membuat maksimum cuplikan menjadi statistik
     ekstrem atas **derau** vertebra yang paling tidak pasti, bukan atas
     kurva. Akibatnya sebaran besar dan inflasi besar (+24° pada `dasar`).
   - Pada kurva berat, pasangannya dijangkar sinyal dan sebaran tertekan oleh
     persaingan di ekor bawah (sd_mc 7,5° < sd pasangan tetap 10,7°).
5. **Ini bukan artefak σ̂ yang terlalu lebar.** Pada k = 0,4, yaitu skala
   ketika τ kira-kira sama dengan galat kemiringan nyata (X2), pembalikan
   tetap ada (−0,35 sampai −0,44; dropout −0,04), laju ganti 56–94%, dan ρ
   terhadap galat tetap −0,24 sampai −0,02.

Inflasi tidak memeringkat galat (−0,27 sampai −0,09). Bias *winner's curse*
pada cuplikan tidak membawa informasi galat.

## Mekanisme lengkap untuk naskah

Sudut Cobb resmi adalah **maksimum atas 136 sudut pasangan**. Di bawah derau
landmark, maksimum itu berpindah pasangan pada 74–98% cuplikan (k = 1, bergantung lengan dan tertil).

- **Kurva ringan.** Banyak pasangan hampir seri (≈ 78 dari 136 dalam 1 sd),
  sehingga pemenangnya ditentukan vertebra paling berderau. Hasilnya sebaran
  dan inflasi besar.
- **Kurva berat.** Pasangan dijangkar sinyal, sehingga sebarannya kecil.

Galat yang terealisasi justru **naik** dengan keparahan (+0,24 sampai +0,46).
Sebarannya mengikuti kerataan profil kemiringan, sedangkan galatnya mengikuti
keparahan. Keduanya berlawanan arah, sehingga ρ(sd, galat) ≤ 0.

Jalur yang sama dengan pasangan tetap tidak berbalik dan meneruskan informasi
σ̂ (X1b, X2). **Lokasi kegagalannya adalah operator maksimum.**

## Batasan

- Mediasi lewat ρ parsial Spearman bersifat deskriptif, bukan kausal formal.
  Laju ganti dan keparahan sama-sama turunan profil kemiringan.
- X3b eksploratif. Ambang "3 τ terbesar" dipilih sekali dan tidak disetel.
- Satu dataset, n = 150. CI per ukuran tersedia di JSON.
