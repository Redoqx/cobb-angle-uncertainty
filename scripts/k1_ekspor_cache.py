"""Salin cache prediksi K1 tanpa besaran dari acuan AASCE (sudut acuan, galat).

    conda run -n skoliosis python scripts/k1_ekspor_cache.py TUJUAN [k1|k1u]
Yang disalin: landmark TAKSIRAN, sigma-hat, pemetaan kanvas, tinggi citra, sudut
taksiran, nama berkas. k1_ukur.py membaca acuan dari AASCE milik pemakai.
Prediksi Spinal-AI2024 (spinal-*.npz) tidak disalin: memuat sudut acuan dataset yang lisensinya
tidak dinyatakan.
"""
import sys
from pathlib import Path
import numpy as np
AKAR = Path(__file__).resolve().parents[1]
BOLEH = ("mu", "sigma", "balik", "tinggi", "sudut_pred", "nama")
ke = Path(sys.argv[1]); ke.mkdir(parents=True, exist_ok=True); n = 0
putaran = sys.argv[2] if len(sys.argv) > 2 else "k1"
for f in sorted((AKAR / "results" / "e1-cache" / putaran).glob("*-seed*-k*.npz")):
    if f.name.startswith("spinal-"):
        continue
    c = np.load(f)
    np.savez_compressed(ke / f.name, **{k: c[k] for k in c.files if k.split("_", 1)[1] in BOLEH}); n += 1
print(n, "berkas cache disalin ke", ke)
