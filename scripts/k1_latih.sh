#!/usr/bin/env bash
# K1 -- latih semua lengan-lipatan-seed; aman diulang (melewati yang sudah ada).
#   scripts/k1_latih.sh ringan|resnet
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
jalan() { # tag seed lipatan argumen...
  t=$1; s=$2; f=$3; shift 3
  n="k1-$t-k$f-seed$s"
  [ -f "results/t4/$n.pt" ] && return
  conda run -n skoliosis python scripts/train_hetero.py --seed "$s" --split "configs/split-k1/split-k$f.yaml" \
    --tag "k1-$t-k$f" "$@" > "logs/$n.log" 2>&1 || echo "GAGAL $n"
  echo "$(date +%H:%M) $n"
}
if [ "$1" = resnet ]; then
  for f in 0 1 2 3 4; do jalan p-resnet 0 $f --backbone resnet50; done
else
  for s in 0 1 2 3 4; do for f in 0 1 2 3 4; do
    jalan dasar $s $f
    if [ $s -le 2 ]; then
      jalan plafon $s $f --log-var-maks 14
      jalan m-dropout $s $f --rugi mse --dropout 0.2
    fi
  done; done
fi
echo SELESAI "$1"
