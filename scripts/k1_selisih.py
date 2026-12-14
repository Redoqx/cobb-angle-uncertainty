"""K1 -- selisih rho berpasangan antarkondisi (bootstrap klaster yang sama). -> results/k1-selisih.json
CI persentil 95% dan CI simultan max-|t| atas 5 lengan per kontras. Sekunder (ditambahkan sesudah K1 terlihat)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402


def _hasil():
    from scripts.k1_cache import HASIL
    HASIL.mkdir(parents=True, exist_ok=True)
    return HASIL
from scripts.k1_analisis import LENGAN, ci, stat  # noqa: E402

K = {"donor_terskala-bebas": (("sdz", "err"), ("sd", "err")), "donor_mentah-bebas": (("sdr", "err"), ("sd", "err")),
     "oracle-bebas": (("sdor", "err"), ("sd", "err")), "tetap_oracle-tetap_bebas": (("tetapor", "err_t"), ("tetap", "err_t")),
     "tetap_donor-tetap_bebas": (("tetapz", "err_t"), ("tetap", "err_t")), "k04-k1": (("sd04", "err"), ("sd", "err")),
     "yhat-sd": (("yh", "err"), ("sd", "err")), "keparahan: sd-konstan": (("sd", "ac"), ("sdkons", "ac"))}
out = {}
for nm, (a, b) in K.items():
    T, Bm, out[nm] = [], [], {}
    for l in LENGAN:
        x, y = stat(l, *a), stat(l, *b); T.append(x[0] - y[0]); Bm.append(x[1] - y[1])
    T, Bm = np.array(T), np.stack(Bm, 1); se = Bm.std(0, ddof=1); c = np.percentile(np.abs((Bm - Bm.mean(0)) / se).max(1), 95)
    for i, l in enumerate(LENGAN):
        out[nm][l] = {"T": round(float(T[i]), 3), "ci95": ci(Bm[:, i]), "simultan95": [round(float(T[i] - c * se[i]), 3), round(float(T[i] + c * se[i]), 3)]}
        print(nm, l, out[nm][l])
(_hasil() / "k1-selisih.json").write_text(json.dumps(out, indent=1) + "\n")
