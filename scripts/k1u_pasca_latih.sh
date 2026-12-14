#!/usr/bin/env bash
# K1u -- jalankan sesudah kedua aliran k1u_latih.sh selesai: cache, ukur, 25 uji, Kordon, Spinal-AI2024.
cd "$(dirname "$0")/.." || exit 1
export K1_PUTARAN=k1u
set -e
py() { conda run -n skoliosis python "$@"; }
py scripts/k1_cache.py                      # GPU
py scripts/k1_ukur.py
py scripts/k1_analisis.py                   # -> results/k1u-utama.json
py scripts/k3_kordon.py
K1_UKUR=ukur-kordon.npz K1_AKHIRAN=-kordon py scripts/k1_analisis.py   # -> results/k1u-utama-kordon.json
py scripts/k3_spinal.py prediksi            # GPU
py scripts/k3_spinal.py analisis            # -> results/k1u-spinal.json
echo PASCA-LATIH SELESAI "$(date)"
