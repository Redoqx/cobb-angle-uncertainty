"""dx-contoh dari prediksi K1 (dasar seed 0, citra uji lipatan per pasien).

    conda run -n skoliosis python scripts/figures_contoh_k1.py
Aturan pilih sama dengan figures_contoh_radiograf.py (dibekukan di sana; tidak
diubah sesudah melihat hasil K1). Keluaran memuat piksel radiograf: diabaikan git.
"""
from __future__ import annotations
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
from scripts import figures_contoh_radiograf as G  # noqa: E402
from scripts.k1_cache import KE  # noqa: E402
from scripts.x_bersama import acuan_asli  # noqa: E402
from src.data import transforms as T  # noqa: E402


def muat(*_):
    d = {k: [] for k in ("mu", "sigma", "balik", "tinggi", "sudut_pred", "sudut_acuan", "nama")}
    for f in range(5):
        c = np.load(KE / ("dasar-seed0-k%d.npz" % f))
        for k in d:
            d[k].append(c["uji_" + k])
    d = {k: np.concatenate(v) for k, v in d.items()}
    d["pred_asli"] = np.stack([T.terapkan_titik(b, m) for b, m in zip(d["balik"], d["mu"])])
    d["ref_asli"] = np.stack([acuan_asli(str(n)) for n in d["nama"]])
    return d


G.muat = muat
G.rng_citra = lambda s: (np.random.default_rng([20261130, i]) for i in range(478))
if __name__ == "__main__":
    G.main()
