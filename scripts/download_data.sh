#!/usr/bin/env bash
# Unduh ketiga dataset proyek. Jalankan dari root repo:
#   bash scripts/download_data.sh
# Memuat .env kalau ada. Per 2026-09-07 TIDAK ada token yang dibutuhkan.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a

# ---------- 1. AASCE / SpineWeb Dataset 16 (citra + anotasi asli) ----------
# Sumber resmi SpineWeb (spineweb.digitalimaginggroup.ca) sudah OFFLINE
# (domain tidak lagi resolve, dicek 2026-09-07). Dipakai mirror Kaggle,
# yang saat ini melayani unduhan anonim tanpa token.
#
# `?datasetVersionNumber=1` WAJIB (dicek 2026-10-26): tanpa parameter itu
# endpoint unduhan membalas 404, padahal halaman datasetnya tetap 200 dan
# API `datasets/view` tetap melaporkan berkasnya ada. Jangan dibuang.
AASCE_DIR="$ROOT/data/aasce"
AASCE_SLUG="wahyurahmaniar/aasce-miccai-2019-x-ray-dataset"
mkdir -p "$AASCE_DIR"
if [ ! -f "$AASCE_DIR/aasce-kaggle.zip" ]; then
  echo ">> Mengunduh AASCE dari Kaggle ($AASCE_SLUG)"
  if [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; then
    curl -fSL --retry 3 -u "$KAGGLE_USERNAME:$KAGGLE_KEY" \
      -o "$AASCE_DIR/aasce-kaggle.zip" \
      "https://www.kaggle.com/api/v1/datasets/download/$AASCE_SLUG?datasetVersionNumber=1"
  else
    curl -fSL --retry 3 -o "$AASCE_DIR/aasce-kaggle.zip" \
      "https://www.kaggle.com/api/v1/datasets/download/$AASCE_SLUG?datasetVersionNumber=1"
  fi
fi
unzip -n -q "$AASCE_DIR/aasce-kaggle.zip" -d "$AASCE_DIR/extracted"

# ---------- 2. Anotasi terkurasi Kordon (Zenodo) ----------
# DOI 10.5281/zenodo.4413665. Memperbaiki label noise pada anotasi asli.
# Berisi juga anotasi untuk 128 citra UJI resmi (citranya sendiri tidak ada).
ZEN_DIR="$ROOT/data/zenodo-curated"
mkdir -p "$ZEN_DIR"
cd "$ZEN_DIR"
for k in annotations_train.zip annotations_test.zip \
         correction_train.csv correction_test.csv correction.xlsx; do
  [ -f "$k" ] || curl -fSL --retry 3 -o "$k" \
    "https://zenodo.org/api/records/4413665/files/$k/content"
done
# Checksum resmi dari rekaman Zenodo — unduhan rusak akan ketahuan di sini.
cat > checksums.md5 <<'CKSUM'
d2781392330c4142d9ad35550e1eae10 *annotations_test.zip
03c7fa5524063ee2d8862bf8b45cc728 *annotations_train.zip
93bbb2be63c197fbb44fcdca601f9b21 *correction.xlsx
e36e36f35ca4fc014ccaa49f03d6fcbf *correction_test.csv
810b4d6f5816abf9c1cedac627644fc2 *correction_train.csv
CKSUM
md5sum -c checksums.md5
unzip -n -q annotations_train.zip -d ann_train
unzip -n -q annotations_test.zip  -d ann_test
cd "$ROOT"

# ---------- 3. Spinal-AI2024 ----------
# Citra JPG disimpan langsung di repo GitHub (bukan LFS), ~527 MB.
#
# JANGAN pakai `git clone` (dicek 2026-11-01): untuk repo sebesar ini
# GitHub sering memutus pack di tengah jalan — "curl 56 Recv failure:
# Connection reset by peer", exit 128, dan direktori tujuan ditinggal
# kosong sehingga seluruh unduhan harus dimulai dari nol. Tarball
# codeload bisa dilanjutkan dengan `curl -C -`, jadi gangguan jaringan
# hanya menyambung, bukan mengulang.
SPINAL_DIR="$ROOT/data/spinal-ai2024"
SPINAL_TAR="$SPINAL_DIR/spinal-ai2024.tar.gz"
mkdir -p "$SPINAL_DIR"
if [ ! -d "$SPINAL_DIR/repo" ]; then
  echo ">> Mengunduh tarball Spinal-AI2024 (~527 MB, bisa dilanjutkan)"
  curl -fSL -C - --retry 5 --retry-delay 5 --retry-all-errors \
    -o "$SPINAL_TAR" \
    "https://codeload.github.com/Ernestchenchen/Spinal-AI2024/tar.gz/refs/heads/main"
  # Tarball membungkus semuanya dalam satu direktori ber-hash
  # (Spinal-AI2024-<sha>); --strip-components=1 membuangnya agar isinya
  # mendarat di repo/ seperti hasil clone.
  echo ">> Mengekstrak"
  mkdir -p "$SPINAL_DIR/repo"
  tar -xzf "$SPINAL_TAR" -C "$SPINAL_DIR/repo" --strip-components=1
fi
unzip -n -q "$SPINAL_DIR/repo/Spinal_AI2024_train__annotation.zip" -d "$SPINAL_DIR/repo/annotations"
unzip -n -q "$SPINAL_DIR/repo/Spinal_AI2024_test_annotation.zip"   -d "$SPINAL_DIR/repo/annotations"

# ---------- 4. 98 citra uji AASCE, TANPA label (opsional) ----------
# Hanya diunduh kalau SKOLIOSIS_UNDUH_UJI98=1. Citra ini TIDAK menutup gap
# test split — tanpa ground truth, nama berkas tidak cocok dengan ann_test
# Kordon, dan jumlahnya 98 bukan 128. Baca data/aasce-test-98/BACA-DULU.md
# sebelum memakainya. Sumber: tautan Dropbox pada
# https://github.com/YingJGuo/RouterNet/issues/1 — bukan kanal resmi, jadi
# bisa hilang kapan saja.
if [ "${SKOLIOSIS_UNDUH_UJI98:-0}" = "1" ]; then
  T98_DIR="$ROOT/data/aasce-test-98"
  mkdir -p "$T98_DIR"
  if [ ! -f "$T98_DIR/Archive.zip" ]; then
    echo ">> Mengunduh 98 citra uji tanpa label"
    curl -fSL -C - --retry 5 -o "$T98_DIR/Archive.zip" \
      "https://www.dropbox.com/scl/fi/nvfqc9t92i0e4rh4f0gz2/Archive.zip?rlkey=ohwud8jbkv5joozysg7mym0lt&dl=1"
  fi
  echo "72cc63092d4eac6860215b4d67b1cc0d *Archive.zip" > "$T98_DIR/checksums.md5"
  ( cd "$T98_DIR" && md5sum -c checksums.md5 )
  unzip -n -q "$T98_DIR/Archive.zip" -d "$T98_DIR/extracted"
fi

echo ">> Selesai."
