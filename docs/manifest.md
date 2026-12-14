# Manifest Reprodusibilitas

> Dibangkitkan `scripts/buat_manifest.py` pada 2026-11-16 22:38 WIB. **Jangan disunting tangan**; jalankan ulang skripnya. Tujuan: roadmap revisi Hari 1 (`review/roadmap_revisi_paper_cobb_angle_16-29_nov_2026.md`) -- setiap angka E0-E4 harus bisa ditunjuk ke bobot, data, split, dan revisi kode di bawah.

## 1. Revisi kode

| Butir | Nilai |
|---|---|
| Commit | `eaaefda164510931de3c5e28bacf4bbf50d7bb5c` |
| Cabang | `main` |
| Pohon kerja bersih | ya |

## 2. Lingkungan

| Butir | Nilai |
|---|---|
| Python | 3.11.16 (conda env `skoliosis`) |
| OS | Linux 7.0.0-43-generic |
| CPU | x86_64 |
| CUDA | 12.8 (NVIDIA GeForce RTX 5050 Laptop GPU) |
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| opencv-python | 5.0.0.93 |
| pyyaml | 6.0.3 |
| `pip freeze` | `docs/manifest-pip-freeze.txt`, SHA-256 `bd3dfcaa73764d76` |

## 3. Split data

`configs/split.yaml`, 331 latih / 100 kalibrasi / 50 uji. Diperiksa `scripts/make_split.py --check` yang menarik ulang dan membandingkan.

| Sidik jari berkas | Sidik jari hitung ulang | Status |
|---|---|---|
| `9e578b4f30bf9f91` | `9e578b4f30bf9f91` | **cocok** |

## 4. Data

Diabaikan git (`/data/`). Sidik jari = SHA-256 atas daftar terurut `<path relatif>\t<sha256 isi>`, jadi berubahnya satu bait atau satu nama berkas mengubahnya.

| Dataset | Berkas | Ukuran | SHA-256 |
|---|---:|---:|---|
| `data/aasce` | 968 | 118.1 MB | `fd77fb825bf7e0ae72bafbe86dc16ad4f30c3aaeeac28d73adf7e15a180a1e29` |
| `data/aasce-test-98` | 201 | 167.4 MB | `c1675e57b78ecdd52743435dbdd663d026cd66c68bed2f70498c89583483aca0` |
| `data/spinal-ai2024` | 20010 | 692.0 MB | `249b1f8ac0acf3b996938c237e9054ad01afbd09b9b1a8e71ef5d7f0ab38c2e2` |
| `data/zenodo-curated` | 615 | 2.1 MB | `52eb5e2b78b57ced24f912758561796b4166274fd06bd04a1c294eb0a1b46827` |

## 5. Bobot model

Diabaikan git (`*.pt`), hanya ada di disk mesin ini.

> **Provenans -- baca sebelum memakai bobot ini.** Angka utama naskah (MAE 6,51 ± 0,48°, Tabel I) berasal dari lengan Windows `t4/seed*`, yang **bobotnya tidak ada lagi**; hanya JSON-nya yang selamat. Yang ada di disk adalah pasangan Linux `dasar-*`, dilatih ulang 2026-11-03 dengan konfigurasi sama (1.836.848 parameter) tetapi mesin dan revisi kode berbeda -- misalnya `spearman_per_citra` 0,343 (Windows) lawan 0,273 (Linux). Eksperimen baru yang butuh bobot (E1, E2, E4, dan E3 bila menghitung ulang) karena itu **hanya bisa memakai himpunan Linux**, dan tabel naskah yang berasal dari `seed*` tidak bisa dihitung ulang dari bobot. Rincian: `docs/temuan-eksperimen.md` Bagian 1.

| Lengan | Isi | Bobot |
|---|---|---:|
| `dasar` | hetero, NLL, anotasi asli -- pasangan Linux lengan Windows `seed*` (Tabel I) | 5 |
| `m-dropout` | titik tunggal, MSE, dropout 0,2 -- pasangan Linux lengan Windows `dropout-*` | 5 |
| `m-kurasi` | hetero, anotasi terkurasi -- pasangan Linux lengan Windows `kurasi-*` | 5 |
| `p-gabung` | pilot: 16x6 + lantai -20 | 1 |
| `p-lantai` | pilot: lantai log-var -10 -> -20 | 1 |
| `p-petak16` | pilot: kepala pooling 16x6 | 1 |
| `p-petak24` | pilot: kepala pooling 24x9 | 1 |
| `p-resnet` | hetero, backbone ResNet-50 (24,61 M parameter) | 5 |
| `plafon` | hetero, plafon log-var 4 -> 14 | 5 |
| `ulang` | pembagian ulangan r00..r09 untuk daya uji A3 (configs/split-ulang/) | 10 |

Lengan ensemble (`t5t7/m-ensemble-*`) tidak punya bobot sendiri: anggotanya `dasar-seed1..4`, dan kelima barisnya hanya berbeda seed pencuplikan MC.

<details><summary>SHA-256 tiap berkas bobot (39)</summary>

| Berkas | Ukuran | Diubah | SHA-256 |
|---|---:|---|---|
| `results/t4/dasar-seed0.pt` | 7.5 MB | 2026-11-02 06:42 | `9082ed5d4c926698872cbbeb449431ed91a12e281d6347874045e2b1266ed75f` |
| `results/t4/dasar-seed1.pt` | 7.5 MB | 2026-11-02 06:47 | `1264635cce2891155ce2557435e3abd5b90df27e35d58da36c6e5628b97cbfc5` |
| `results/t4/dasar-seed2.pt` | 7.5 MB | 2026-11-02 06:51 | `9ecec1ad1c34e63ed1e4d925fdb8bd6afb06d3d24c7c351a7e5bfca10ea4c940` |
| `results/t4/dasar-seed3.pt` | 7.5 MB | 2026-11-02 06:56 | `91405498a3f4e58bccb7b851e1852774cd9760ac4b56c6939c05bfb411f30a2c` |
| `results/t4/dasar-seed4.pt` | 7.5 MB | 2026-11-02 07:00 | `944da242384b51198d40c45b029df392f1f94c6bce47fe8b6fb8298300e8fbbd` |
| `results/t4/m-dropout-seed0.pt` | 5.8 MB | 2026-11-03 23:07 | `befbaada256a08feb852e40adf5da61d25300b4d1c1eab0813941dbf9b833b1e` |
| `results/t4/m-dropout-seed1.pt` | 5.8 MB | 2026-11-03 23:11 | `9ca7b13eadeb43d6c891b2ddb8dda419a2660bbc1ddbc19c15481a05a63b8595` |
| `results/t4/m-dropout-seed2.pt` | 5.8 MB | 2026-11-03 23:15 | `129652c2bdba3c3b9690a620c4e15ce68dd3cd1050e66853bb06fd19bc50804d` |
| `results/t4/m-dropout-seed3.pt` | 5.8 MB | 2026-11-03 23:22 | `366d9d91d5d7c473a613366854bedb6395a9bb35a45c7363911abca68352ab0b` |
| `results/t4/m-dropout-seed4.pt` | 5.8 MB | 2026-11-03 23:27 | `f16da9e49123bbd7ecb457e283d33c6073718a24c25ec86402f16e5e3b36782b` |
| `results/t4/m-kurasi-seed0.pt` | 7.5 MB | 2026-11-03 22:33 | `6a312c59947272b172a1fb829bf05dccac235e46d985d116e390f61253c9686a` |
| `results/t4/m-kurasi-seed1.pt` | 7.5 MB | 2026-11-03 22:40 | `7bf03551d1f8734c386c5646a35bbe1065f86446425e8b96ebfa334d8ca32bc6` |
| `results/t4/m-kurasi-seed2.pt` | 7.5 MB | 2026-11-03 22:46 | `361e143af0e38ab2d20924db2928ba7ec4951abd9e68b5d16081fffa76c29e73` |
| `results/t4/m-kurasi-seed3.pt` | 7.5 MB | 2026-11-03 22:53 | `1495412b7233bcd2254867aea6158feb97e03a486c84d6e57c8edb1265679b38` |
| `results/t4/m-kurasi-seed4.pt` | 7.5 MB | 2026-11-03 23:01 | `4b0adf9276a77dc6eeeb57ab0945129ed06a95c106786c4990d5a41c9336ce3b` |
| `results/t4/p-gabung-seed0.pt` | 17.5 MB | 2026-11-02 19:07 | `38e878993d1ed12948797edc3284a920a7b639c3b3c58e69d58f1ec3f537a2cb` |
| `results/t4/p-lantai-seed0.pt` | 7.5 MB | 2026-11-02 17:55 | `2fb0e25b5f36b18d24e2a855e3113b86de3ed39594f17e4b73e2cf95c7b0728d` |
| `results/t4/p-petak16-seed0.pt` | 17.5 MB | 2026-11-02 18:01 | `041c48839e110ed132e74fa3997be986789ab9bfb2a33cb43868e5ebd1c3137c` |
| `results/t4/p-petak24-seed0.pt` | 34.2 MB | 2026-11-02 18:09 | `b0ff61dc4a1dfb844dbe3b96a83537362578b664c01267422e5f652d4e8157ac` |
| `results/t4/p-resnet-seed0.pt` | 98.8 MB | 2026-11-02 19:02 | `21d180292c6e57a52eeb7d8065774d129403f3b98d4d42fa349e5dbb74fc1a98` |
| `results/t4/p-resnet-seed1.pt` | 98.8 MB | 2026-11-02 20:05 | `9cc88c04d3a15eaf93a8b52191619470e513adb201d7682a10bca0fe6667e564` |
| `results/t4/p-resnet-seed2.pt` | 98.8 MB | 2026-11-02 21:09 | `ca877679c8e4990e276607f20f5eef7c5f805e1ab6e432e0d97645ada7da9b6e` |
| `results/t4/p-resnet-seed3.pt` | 98.8 MB | 2026-11-02 21:49 | `68d5855ad7a3bd4b5aad63a18cc9238356358e2e19c34311e71f6318d7a5a0cf` |
| `results/t4/p-resnet-seed4.pt` | 98.8 MB | 2026-11-02 22:52 | `1857092a839c8177dec54edfc97f1391069d1e57f9d7c24fe68bb48fd58009ae` |
| `results/t4/plafon-seed0.pt` | 7.5 MB | 2026-11-02 06:17 | `d6b438756f863e713ec415c6d389c1ee3441be882338ce95caa716a77c94b29e` |
| `results/t4/plafon-seed1.pt` | 7.5 MB | 2026-11-02 06:22 | `315a363a8d8f095615ba5e75ff39bfed412ed7fe4c3bfea18e0689470632e1e9` |
| `results/t4/plafon-seed2.pt` | 7.5 MB | 2026-11-02 06:27 | `9ddfa5b056769c89b9c0e8673019e1bea18b312539f9a1c11bf89762bb42bf7c` |
| `results/t4/plafon-seed3.pt` | 7.5 MB | 2026-11-02 06:31 | `699c68e644d74acaae7aeedb7277684c323df6c582eee698f9c55f71ed531ecb` |
| `results/t4/plafon-seed4.pt` | 7.5 MB | 2026-11-02 06:36 | `7b1f5019b934cfd79df66c63fc183848951db5a764b8b4c5b2c018cfc7e98639` |
| `results/t4/ulang00-seed0.pt` | 7.5 MB | 2026-11-02 07:09 | `051e7feaa00a947e2f12ea9bf10645b5b98a727a166e7caea987abc9ef76686d` |
| `results/t4/ulang01-seed0.pt` | 7.5 MB | 2026-11-02 07:14 | `592b4874aa016debbf2e3e7cd50d02b20ca004506a215b8943119869668ad163` |
| `results/t4/ulang02-seed0.pt` | 7.5 MB | 2026-11-02 07:23 | `12f2a6bf93a8afe51e6e00896ddb2295f962fc8de180dcdf76396fdbf0ec5560` |
| `results/t4/ulang03-seed0.pt` | 7.5 MB | 2026-11-02 07:29 | `15a04a30935d1a9595ba14413f67ae1ffb24f561749ebe9995c979f6a34bd4cc` |
| `results/t4/ulang04-seed0.pt` | 7.5 MB | 2026-11-02 07:37 | `de67c3711e8ca99212ba34193aca0f57287c47550af5a9066aa91066f7b3476d` |
| `results/t4/ulang05-seed0.pt` | 7.5 MB | 2026-11-02 07:42 | `b52ca1e6c95f555be78f9e4c5b5ee45458bad85886872a7ae4e67541298480f7` |
| `results/t4/ulang06-seed0.pt` | 7.5 MB | 2026-11-02 07:47 | `2522259f9423d7da67ba7a36ddb8a043abe7f7b3143aa1f6f56696ec1cf2c1cb` |
| `results/t4/ulang07-seed0.pt` | 7.5 MB | 2026-11-02 07:51 | `3995e1fa10bb28240332288e9ab37079972e5e552b8fcc4a5b461267d2617445` |
| `results/t4/ulang08-seed0.pt` | 7.5 MB | 2026-11-02 07:55 | `cd8839ce0eb89cd870a6755c751667cb1d78405d916fa0d68a1513b55c63ec39` |
| `results/t4/ulang09-seed0.pt` | 7.5 MB | 2026-11-02 08:04 | `e990be686d509c3ceada77969f6cdea9a1e432b2b861ca9c50f146a43b92ba1e` |

</details>

## 6. Seed

| Tahap | Seed | Sumber |
|---|---|---|
| Pembagian data | `SEED_SPLIT` di `scripts/make_split.py` | sidik jari Bagian 3 |
| Pelatihan | 0-4 (`--seed`) | `scripts/train_hetero.py` |
| MC, set kalibrasi | sama dengan seed pelatihan | `scripts/eval_uncertainty.py:231` |
| MC, set uji | seed pelatihan + 1000 | `scripts/eval_uncertainty.py:232` |
| Simulasi Tabel XII | 20261102 | `scripts/mekanisme_pembalikan.py --seed` |

## 7. JSON hasil (195 berkas)

Masuk riwayat git; inilah bukti di balik tiap angka naskah. SHA-256 dicatat supaya perubahan diam-diam antara manifest dan submisi terlihat.

<details><summary>Daftar lengkap</summary>

| Berkas | SHA-256 (16 digit) |
|---|---|
| `results/banding-mesin.json` | `b027206e550f43cc` |
| `results/cakupan-mentah.json` | `4f6c6bfc44e9ccbf` |
| `results/daya-uji-null.json` | `840e22c230ae79e3` |
| `results/dosis-lengan.json` | `f18f32d2ef120811` |
| `results/e0-toleransi-plafon.json` | `a72a24cd89efccd0` |
| `results/e1-skala-sigma.json` | `0fe4ab3ff319bc84` |
| `results/e2-perturbasi-terstruktur.json` | `1368cf7014b3ac83` |
| `results/e3-bootstrap.json` | `922d822fa7fc690e` |
| `results/e4-conformal-konstan.json` | `072d18818bac52d3` |
| `results/efisiensi-linux.json` | `2c7ca1d2071d483c` |
| `results/efisiensi-titik-tunggal-linux.json` | `7bb92ecf4ce4d367` |
| `results/efisiensi-titik-tunggal.json` | `36286b714cc5e421` |
| `results/efisiensi.json` | `4f6f3f2fbdfec171` |
| `results/kontrol-rantai-terkoreksi-dasar.json` | `110a7d4a1f171551` |
| `results/mekanisme-pembalikan.json` | `25d181ab4cff2275` |
| `results/saturasi-jepitan.json` | `bc28a9d4a5526800` |
| `results/t3/abl16x6-seed0.json` | `0da96ffc3e11d561` |
| `results/t3/m-seed0.json` | `f19d52a7fd8249a6` |
| `results/t3/m-seed1.json` | `d2ef132c14debd2d` |
| `results/t3/m-seed2.json` | `912f4442abba1033` |
| `results/t3/m-seed3.json` | `f5911b3200dbf9bd` |
| `results/t3/m-seed4.json` | `a459b864595f27be` |
| `results/t3/seed0.json` | `9f4a49b3d4701dec` |
| `results/t3/seed1.json` | `36bd98737f9676e6` |
| `results/t3/seed2.json` | `d0a7fde43308d4ee` |
| `results/t3/seed3.json` | `00892173f1a1fb70` |
| `results/t3/seed4.json` | `0ace7a085b555f85` |
| `results/t4/dasar-seed0-riwayat.json` | `15b36511336e0943` |
| `results/t4/dasar-seed0.json` | `4c1f9b520b3b17c9` |
| `results/t4/dasar-seed1-riwayat.json` | `2d30dfae78a8de20` |
| `results/t4/dasar-seed1.json` | `ab0bc2659125e1c7` |
| `results/t4/dasar-seed2-riwayat.json` | `12801819a4f2796f` |
| `results/t4/dasar-seed2.json` | `dde1064638855b2c` |
| `results/t4/dasar-seed3-riwayat.json` | `38da37fa29fc84ca` |
| `results/t4/dasar-seed3.json` | `ad6951b9c3c8a8bd` |
| `results/t4/dasar-seed4-riwayat.json` | `4b3a2355c75b158b` |
| `results/t4/dasar-seed4.json` | `4787e74eb4b2616c` |
| `results/t4/dropout-seed0-riwayat.json` | `81371f7c6dcb0930` |
| `results/t4/dropout-seed0.json` | `94bc7e1f2a0e5340` |
| `results/t4/dropout-seed1-riwayat.json` | `5ec4747726e41ea1` |
| `results/t4/dropout-seed1.json` | `9d64d69c2fc66d5b` |
| `results/t4/dropout-seed2-riwayat.json` | `deee4f25ac351b29` |
| `results/t4/dropout-seed2.json` | `698b8b61fd81bca9` |
| `results/t4/dropout-seed3-riwayat.json` | `20d644a6a7c1210e` |
| `results/t4/dropout-seed3.json` | `f601c37bb4cdc42c` |
| `results/t4/dropout-seed4-riwayat.json` | `57dd8ede45c994fc` |
| `results/t4/dropout-seed4.json` | `9a3a35649f542498` |
| `results/t4/kurasi-seed0-riwayat.json` | `0846a3894ed8768b` |
| `results/t4/kurasi-seed0.json` | `76f5f5917fe1da05` |
| `results/t4/kurasi-seed1-riwayat.json` | `86ff017a27cca638` |
| `results/t4/kurasi-seed1.json` | `d80e25df7801b87a` |
| `results/t4/kurasi-seed2-riwayat.json` | `535d7ef810421eca` |
| `results/t4/kurasi-seed2.json` | `96b74e51b7a92d69` |
| `results/t4/kurasi-seed3-riwayat.json` | `964b6c6527ab6753` |
| `results/t4/kurasi-seed3.json` | `33af83d069836945` |
| `results/t4/kurasi-seed4-riwayat.json` | `1a0a28743246aa83` |
| `results/t4/kurasi-seed4.json` | `3fafd1e9a24dd350` |
| `results/t4/m-dropout-seed0-riwayat.json` | `ad11e7e1416e90b6` |
| `results/t4/m-dropout-seed0.json` | `1cede9711c6c0df2` |
| `results/t4/m-dropout-seed1-riwayat.json` | `24fa9ac81c25ad29` |
| `results/t4/m-dropout-seed1.json` | `96aabf7900ad419f` |
| `results/t4/m-dropout-seed2-riwayat.json` | `22fb19e1714ff4cd` |
| `results/t4/m-dropout-seed2.json` | `fe60d8799ba3e5b7` |
| `results/t4/m-dropout-seed3-riwayat.json` | `bda6d8ac44506331` |
| `results/t4/m-dropout-seed3.json` | `cbba18d922a36306` |
| `results/t4/m-dropout-seed4-riwayat.json` | `0a581e1eec0648bc` |
| `results/t4/m-dropout-seed4.json` | `950e52f98531ebe9` |
| `results/t4/m-kurasi-seed0-riwayat.json` | `f79e7ffa7d411055` |
| `results/t4/m-kurasi-seed0.json` | `9371dfab3f7f8a9f` |
| `results/t4/m-kurasi-seed1-riwayat.json` | `0537776727b42317` |
| `results/t4/m-kurasi-seed1.json` | `a7a7bd9181e9c79b` |
| `results/t4/m-kurasi-seed2-riwayat.json` | `b5fa7a221218969d` |
| `results/t4/m-kurasi-seed2.json` | `bf95a099bd7ea1ce` |
| `results/t4/m-kurasi-seed3-riwayat.json` | `0ac304f69b4821fb` |
| `results/t4/m-kurasi-seed3.json` | `1d6a2cdd4059d569` |
| `results/t4/m-kurasi-seed4-riwayat.json` | `b858ae4998fb92c2` |
| `results/t4/m-kurasi-seed4.json` | `c83de80950224a3a` |
| `results/t4/p-gabung-seed0-riwayat.json` | `71ce4944828e4e2d` |
| `results/t4/p-gabung-seed0.json` | `f234db386edbf4dd` |
| `results/t4/p-lantai-seed0-riwayat.json` | `898208d86e1d0e15` |
| `results/t4/p-lantai-seed0.json` | `334098669702ab02` |
| `results/t4/p-petak16-seed0-riwayat.json` | `2755d67f23706d4b` |
| `results/t4/p-petak16-seed0.json` | `d4478fdecac07c36` |
| `results/t4/p-petak24-seed0-riwayat.json` | `c64d9d88ec7b4be4` |
| `results/t4/p-petak24-seed0.json` | `d5757fdba7f78ecc` |
| `results/t4/p-resnet-seed0-riwayat.json` | `eabf202cd6b6eedb` |
| `results/t4/p-resnet-seed0.json` | `6e6ad176d833c3ca` |
| `results/t4/p-resnet-seed1-riwayat.json` | `fc5473f1b2db54e4` |
| `results/t4/p-resnet-seed1.json` | `90ab2c15f38962e7` |
| `results/t4/p-resnet-seed2-riwayat.json` | `eb9c4b528e188be5` |
| `results/t4/p-resnet-seed2.json` | `81dd53518f791379` |
| `results/t4/p-resnet-seed3-riwayat.json` | `0568cbb00a79681e` |
| `results/t4/p-resnet-seed3.json` | `5a55b4c75e85c32d` |
| `results/t4/p-resnet-seed4-riwayat.json` | `518a38d47b2c47c0` |
| `results/t4/p-resnet-seed4.json` | `558250c78a9e2f78` |
| `results/t4/plafon-seed0-riwayat.json` | `c8664d04f99881b9` |
| `results/t4/plafon-seed0.json` | `6ce593346e1a2367` |
| `results/t4/plafon-seed1-riwayat.json` | `024cca13c900735a` |
| `results/t4/plafon-seed1.json` | `3e92bfc402a3f7a2` |
| `results/t4/plafon-seed2-riwayat.json` | `ad744c7d33f84283` |
| `results/t4/plafon-seed2.json` | `c52e931106a1d4de` |
| `results/t4/plafon-seed3-riwayat.json` | `aef6ef9039d2481b` |
| `results/t4/plafon-seed3.json` | `3a07b66877c34e0f` |
| `results/t4/plafon-seed4-riwayat.json` | `d3e91d3454b2eb85` |
| `results/t4/plafon-seed4.json` | `1ae99f0d0f75a20c` |
| `results/t4/seed0-riwayat.json` | `55bb7e98b3fc12b4` |
| `results/t4/seed0.json` | `003e79fe559debdd` |
| `results/t4/seed1-riwayat.json` | `7fd27ea289000c80` |
| `results/t4/seed1.json` | `0e26eff9e49e75fb` |
| `results/t4/seed2-riwayat.json` | `124c3d5f72c61d3b` |
| `results/t4/seed2.json` | `777a908f397bea3e` |
| `results/t4/seed3-riwayat.json` | `a335ba6164dfb105` |
| `results/t4/seed3.json` | `1f8fd97ffd6c9ca9` |
| `results/t4/seed4-riwayat.json` | `9502bd15763eb321` |
| `results/t4/seed4.json` | `cf5d946ceac11c44` |
| `results/t4/ulang00-seed0-riwayat.json` | `38de4824d9358f25` |
| `results/t4/ulang00-seed0.json` | `3c84a22e1b8f0ad6` |
| `results/t4/ulang01-seed0-riwayat.json` | `4917a16618f3dfe0` |
| `results/t4/ulang01-seed0.json` | `ec139e8b434e3a49` |
| `results/t4/ulang02-seed0-riwayat.json` | `f60772ff540a4d38` |
| `results/t4/ulang02-seed0.json` | `be8060e33db4c981` |
| `results/t4/ulang03-seed0-riwayat.json` | `c4ef8e1f5b2a02ac` |
| `results/t4/ulang03-seed0.json` | `aec7acb284439c81` |
| `results/t4/ulang04-seed0-riwayat.json` | `68a85ba6531062a1` |
| `results/t4/ulang04-seed0.json` | `f3f80eab11f16b70` |
| `results/t4/ulang05-seed0-riwayat.json` | `dececb36cb4d9df5` |
| `results/t4/ulang05-seed0.json` | `d22d143aa5a2a6a5` |
| `results/t4/ulang06-seed0-riwayat.json` | `1483b103f4f398f0` |
| `results/t4/ulang06-seed0.json` | `1a01af1d0084049e` |
| `results/t4/ulang07-seed0-riwayat.json` | `264b1a937721a8d8` |
| `results/t4/ulang07-seed0.json` | `10e40ffe728e9c3c` |
| `results/t4/ulang08-seed0-riwayat.json` | `63f35fab4a679b30` |
| `results/t4/ulang08-seed0.json` | `7e43ad4087489e74` |
| `results/t4/ulang09-seed0-riwayat.json` | `b3565139df50cc67` |
| `results/t4/ulang09-seed0.json` | `29167859d1e77324` |
| `results/t5t7/dasar-seed0.json` | `0a169c25bc155ef6` |
| `results/t5t7/dasar-seed1.json` | `ca49deab2cce7712` |
| `results/t5t7/dasar-seed2.json` | `23bc95487b203de8` |
| `results/t5t7/dasar-seed3.json` | `74251ab83c96b171` |
| `results/t5t7/dasar-seed4.json` | `ef766947c9584544` |
| `results/t5t7/dropout-seed0.json` | `cf2677e868926a70` |
| `results/t5t7/dropout-seed1.json` | `e813e314732698d7` |
| `results/t5t7/dropout-seed2.json` | `5464e4f7fa7098f7` |
| `results/t5t7/dropout-seed3.json` | `4dfab98e363b494e` |
| `results/t5t7/dropout-seed4.json` | `d7d71a376d81de91` |
| `results/t5t7/ensemble-seed0.json` | `8ff48c43582fa2a1` |
| `results/t5t7/ensemble-seed1.json` | `6da71ea47f4eff93` |
| `results/t5t7/ensemble-seed2.json` | `2a888cb3e98b5449` |
| `results/t5t7/ensemble-seed3.json` | `1ed21bc35e3344cb` |
| `results/t5t7/ensemble-seed4.json` | `daac064a6fe3dbd0` |
| `results/t5t7/kurasi-seed0.json` | `76ea5f2fa1da1501` |
| `results/t5t7/kurasi-seed1.json` | `bbc21a723228c262` |
| `results/t5t7/kurasi-seed2.json` | `36d0a30079e93b7b` |
| `results/t5t7/kurasi-seed3.json` | `6b017d2358f7ecee` |
| `results/t5t7/kurasi-seed4.json` | `42c161751def2128` |
| `results/t5t7/m-dropout-seed0.json` | `580c0841c5cc0af2` |
| `results/t5t7/m-dropout-seed1.json` | `67a27a9108cb6360` |
| `results/t5t7/m-dropout-seed2.json` | `389ad2047077f9ac` |
| `results/t5t7/m-dropout-seed3.json` | `4eb10109dbae7516` |
| `results/t5t7/m-dropout-seed4.json` | `27f71751e3e9f9c5` |
| `results/t5t7/m-ensemble-seed0.json` | `3bdbdb298009c71a` |
| `results/t5t7/m-ensemble-seed1.json` | `3448c3e5b62413ad` |
| `results/t5t7/m-ensemble-seed2.json` | `0a7d429e2c833026` |
| `results/t5t7/m-ensemble-seed3.json` | `c08a6d4c733099c4` |
| `results/t5t7/m-ensemble-seed4.json` | `da505123359488f8` |
| `results/t5t7/m-kurasi-seed0.json` | `b8005a665f5d47b2` |
| `results/t5t7/m-kurasi-seed1.json` | `23d1885ec86c6cb3` |
| `results/t5t7/m-kurasi-seed2.json` | `13c2ccba6d447da2` |
| `results/t5t7/m-kurasi-seed3.json` | `4b44bdcdaf8b488f` |
| `results/t5t7/m-kurasi-seed4.json` | `9d08964568b09bae` |
| `results/t5t7/p-resnet-seed0.json` | `2ed9cfd278764e20` |
| `results/t5t7/p-resnet-seed1.json` | `f5d78db1c19e3453` |
| `results/t5t7/p-resnet-seed2.json` | `c72bbc390ad29100` |
| `results/t5t7/p-resnet-seed3.json` | `ee0e2395807d2fef` |
| `results/t5t7/p-resnet-seed4.json` | `d9b15dc9e64bdd0f` |
| `results/t5t7/plafon-seed0.json` | `d3e13d4ba4218302` |
| `results/t5t7/plafon-seed1.json` | `a9be229badac4e11` |
| `results/t5t7/plafon-seed2.json` | `33f1d3085a9a7f05` |
| `results/t5t7/plafon-seed3.json` | `a6cf8a3d4bfaaa27` |
| `results/t5t7/plafon-seed4.json` | `0571f50e20117821` |
| `results/t5t7/seed0.json` | `f65f534f8075d125` |
| `results/t5t7/seed1.json` | `36d6be59a200de96` |
| `results/t5t7/seed2.json` | `70f89bd7ddc88e6b` |
| `results/t5t7/seed3.json` | `a5ac47afe8e43182` |
| `results/t5t7/seed4.json` | `afc7bbd29fdd8f67` |
| `results/t5t7/ulang00-seed0.json` | `c772be70a0d059dc` |
| `results/t5t7/ulang01-seed0.json` | `f2b4875138b7b67b` |
| `results/t5t7/ulang02-seed0.json` | `51fe4a4b092d81cb` |
| `results/t5t7/ulang03-seed0.json` | `2c760ba9688cd3dc` |
| `results/t5t7/ulang04-seed0.json` | `6c2f343af26aaea1` |
| `results/t5t7/ulang05-seed0.json` | `f3aabb359eac5170` |
| `results/t5t7/ulang06-seed0.json` | `6e93bb4b919e936d` |
| `results/t5t7/ulang07-seed0.json` | `aa1fb43402f21869` |
| `results/t5t7/ulang08-seed0.json` | `6ac5b81c1c69c6c1` |
| `results/t5t7/ulang09-seed0.json` | `6852999f28e985f4` |

</details>

## 8. Perintah replikasi

Semua dari akar repositori, lingkungan conda `skoliosis`.

```bash
python -I scripts/make_split.py --check                  # split tidak bergeser
python -I -m src.geometry.cobb                           # 4 uji diri geometri
python -I scripts/train_hetero.py --seed 0 --tag dasar   # latih satu seed (ulang 0-4)
python -I scripts/eval_uncertainty.py --seed 0 --bobot results/t4/dasar-seed0.pt --tag dasar
python -I scripts/kontrol_rantai_terkoreksi.py --tag dasar
python -I scripts/mekanisme_pembalikan.py                # Tabel XII dan kontrolnya
python -I scripts/dosis_lengan.py                        # tab:dose-arms
python -I scripts/tabel_naskah.py                        # seluruh tabel naskah EN
python -I scripts/tabel_naskah.py --id                   # versi ID
python -I scripts/buat_manifest.py                       # manifest ini
```

