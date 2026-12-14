# Reproduksi hasil K1 dan K1u (untuk reviewer)

Paket ini memuat kode, lipatan, protokol, hasil, dan cache prediksi. Citra, landmark, dan
sudut acuan AASCE tidak disertakan; unduh sendiri dengan `bash scripts/download_data.sh`
(tanpa token). Bobot jaringan tidak disertakan; `scripts/k1_latih.sh` melatihnya kembali.

## Lingkungan
Python 3.11; versi pustaka ada di `docs/manifest-pip-freeze.txt`. Urutan di bawah memakai CPU
saja, kecuali pelatihan. Perintah dijalankan dari akar repositori.

## Dari cache prediksi (sekitar 20 menit pada 24 utas)
```bash
python scripts/k1_ukur.py            # ukuran per citra -> results/e1-cache/k1/ukur.npz
python scripts/k1_analisis.py        # 25 uji primer   -> results/k1-konfirmatori.json
python scripts/k1_selisih.py         # selisih berpasangan
python scripts/k2b_lipatan.py        # kebenaran-diketahui
python scripts/k2c_benih.py          # benih dan donor terpisah
python scripts/k1_duplikat.py        # audit radiograf yang sama
python scripts/k1_sensitivitas.py    # sensitivitas dan results/k1-per-lipatan.csv
python scripts/k2d_skor_interval.py  # skor interval dan lebar pada cakupan yang disamakan
python scripts/k2e_bias_dependensi.py # bias vs dependensi pada skor residual donor
python scripts/k1_naskah.py          # tabel dan figur naskah
```
Berkas hasil di `results/` harus tidak berubah. Pelatihan ulang (60 jaringan, sekitar 9 jam
pada satu GPU laptop) tidak menghasilkan angka yang sama persis antarmesin.

Pada mesin yang sama pun hasilnya berbeda, karena benih dikunci tetapi operasi GPU tidak
deterministik. Jaringan acuan lipatan 0 seed 0 (K1u) dilatih ulang empat kali dari klon bersih:
MAE sudut utama 9,13 sampai 10,09 derajat, dibandingkan dengan 8,91 yang tercatat dan 8,53 sampai
9,65 pada kelima seed tercatat (`results/k1u/k5-ulang-latih.json`). Angka naskah direproduksi dari
cache prediksi, bukan dari pelatihan ulang.

## Analisis utama naskah revisi: K1u (sekitar 15 menit pada 24 utas)
Amandemen: `docs/k1u-amandemen-latih-ulang.md`. Semua skrip di atas membaca putaran dari
`K1_PUTARAN`; keluaran sekunder K1u ditulis ke `results/k1u/`.
```bash
export K1_PUTARAN=k1u
python scripts/k1_ukur.py                      # -> results/e1-cache/k1u/ukur.npz
python scripts/k1_analisis.py                  # -> results/k1u-utama.json
python scripts/k3_kordon.py                    # acuan Kordon (butuh data/zenodo-curated)
K1_UKUR=ukur-kordon.npz K1_AKHIRAN=-kordon python scripts/k1_analisis.py   # -> results/k1u-utama-kordon.json
for s in k1_selisih k2d_skor_interval k2e_bias_dependensi k2b_lipatan k2c_benih k1_dosis k1_sensitivitas; do
  python scripts/$s.py
done
K1_UKUR=ukur-kordon.npz python scripts/k1_sensitivitas.py                  # -> results/k1u/k1-sensitivitas-kordon.json
unset K1_PUTARAN; python scripts/k1_naskah.py  # tabel naskah (K1u utama, K1 berdampingan)
```
Uji Spinal-AI2024 (`scripts/k3_spinal.py prediksi` lalu `analisis`) memerlukan bobot jaringan dan
citra Spinal-AI2024; prediksinya tidak disertakan dalam paket karena memuat sudut acuan dataset
yang lisensinya tidak dinyatakan. Pelatihan ulang K1u: `scripts/k1u_latih.sh ringan` dan
`scripts/k1u_latih.sh resnet` (110 jaringan, sekitar 22 jam pada RTX 5050), lalu
`scripts/k1u_pasca_latih.sh`.

## Riwayat protokol
`docs/log-protokol.txt` memuat hash dan tanggal commit protokol, amandemen, kode analisis, dan
hasil di repositori pengembangan yang tertutup. Repositori ini hanya cuplikan tanpa riwayat itu,
sehingga tanggalnya tidak dapat diverifikasi dari sini. Hash commit yang dikutip di `docs/`
merujuk ke repositori pengembangan.
