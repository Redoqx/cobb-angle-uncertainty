#!/usr/bin/env bash
# K1u -- latih ulang pada lipatan komponen audit (docs/k1u-amandemen-latih-ulang.md).
# Aman diulang dan aman bila listrik padam: jaringan yang .pt-nya sudah ada dilewati.
#   scripts/k1u_latih.sh ringan     # 25 acuan + 15 plafon + 15 dropout, lalu anggota ensemble 5..12
#   scripts/k1u_latih.sh resnet     # ResNet-50 seed 0, lalu seed 1 dan 2
# Dua perintah dijalankan bersamaan (dua aliran di satu GPU), seperti putaran K1.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
jalan() { # tag seed lipatan argumen...
  t=$1; s=$2; f=$3; shift 3
  n="k1u-$t-k$f-seed$s"
  [ -f "results/t4/$n.pt" ] && return
  conda run -n skoliosis python scripts/train_hetero.py --seed "$s" --split "configs/split-k1u/split-k$f.yaml" \
    --tag "k1u-$t-k$f" "$@" > "logs/$n.log" 2>&1 || echo "GAGAL $n"
  echo "$(date +%d-%H:%M) $n"
}
if [ "$1" = resnet ]; then
  for s in 0 1 2; do for f in 0 1 2 3 4; do jalan p-resnet $s $f --backbone resnet50; done; done
else
  # tahap 1: replikasi rancangan K1 (ensemble = acuan seed 1..4)
  for s in 0 1 2 3 4; do for f in 0 1 2 3 4; do
    jalan dasar $s $f
    if [ $s -le 2 ]; then
      jalan plafon $s $f --log-var-maks 14
      jalan m-dropout $s $f --rugi mse --dropout 0.2
    fi
  done; done
  # tahap 2: dua ensemble tambahan (acuan seed 5..8 dan 9..12)
  for s in 5 6 7 8 9 10 11 12; do for f in 0 1 2 3 4; do jalan dasar $s $f; done; done
fi
echo SELESAI "$1"
