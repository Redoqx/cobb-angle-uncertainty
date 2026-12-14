"""K1 -- cache prediksi per lengan-seed-lipatan (kalibrasi dan uji). results/e1-cache/k1/ (diabaikan git)."""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import src.runtime  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scripts.e1_cache_prediksi import muat_model, T4  # noqa: E402
from scripts.eval_uncertainty import jalankan  # noqa: E402

# Putaran: k1 (protokol asal) atau k1u (amandemen latih ulang, docs/k1u-amandemen-latih-ulang.md).
PUTARAN = os.environ.get("K1_PUTARAN", "k1")
assert PUTARAN in ("k1", "k1u"), PUTARAN
KE = AKAR / "results" / "e1-cache" / PUTARAN
RENCANA = {"dasar": range(5), "plafon": range(3), "m-dropout": range(3),
           "p-resnet": range(1 if PUTARAN == "k1" else 3), "m-ensemble": range(1 if PUTARAN == "k1" else 3)}
SPLIT_DIR = AKAR / "configs" / ("split-" + PUTARAN)
# keluaran analisis sekunder: results/ untuk k1 (tetap), results/k1u/ untuk putaran latih ulang
HASIL = AKAR / "results" if PUTARAN == "k1" else AKAR / "results" / PUTARAN


def kelompok_putaran():
    """fungsi nama citra -> klaster resampling: nomor berkas (k1) atau komponen audit (k1u)."""
    if PUTARAN == "k1":
        from scripts.k1_lipatan import kelompok
        return kelompok
    import yaml
    kom = yaml.safe_load((SPLIT_DIR / "kelompok.yaml").read_text())
    return kom.__getitem__


def anggota_ensemble(s):
    """seed anggota acuan untuk realisasi ensemble s: {1-4}, {5-8}, {9-12}."""
    return tuple(range(1 + 4 * s, 5 + 4 * s))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lengan", nargs="+", default=list(RENCANA))
    a = ap.parse_args()
    KE.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for l in a.lengan:
        for s in RENCANA[l]:
            for f in range(5):
                ke = KE / ("%s-seed%d-k%d.npz" % (l, s, f))
                if ke.exists():
                    continue
                sumber = {"m-dropout": "dropout", "m-ensemble": "ensemble"}.get(l, "hetero")
                b = ([T4 / ("%s-dasar-k%d-seed%d.pt" % (PUTARAN, f, x)) for x in anggota_ensemble(s)]
                     if l == "m-ensemble" else [T4 / ("%s-%s-k%d-seed%d.pt" % (PUTARAN, l, f, s))])
                if not all(x.exists() for x in b):
                    raise SystemExit("bobot belum ada: %s" % b)
                torch.manual_seed(s)
                m = muat_model(b, dev)
                simpan = {}
                for bag in ("kalibrasi", "uji"):
                    r = jalankan(m, bag, dev, 4, sumber=sumber, k_cuplikan=50,
                                 split=SPLIT_DIR / ("split-k%d.yaml" % f))
                    for k in ("mu", "sigma", "balik", "tinggi", "sudut_pred", "sudut_acuan", "galat_px", "nama"):
                        simpan["%s_%s" % (bag, k)] = np.asarray(r[k])
                np.savez_compressed(ke, **simpan)
                print(ke.name, flush=True)


if __name__ == "__main__":
    main()
