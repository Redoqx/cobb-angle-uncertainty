"""K2d -- skor interval proper dan lebar pada cakupan yang disamakan. PASCA-HOC (revisi 4).

    conda run -n skoliosis python scripts/k2d_skor_interval.py
Butuh results/e1-cache/k1/ukur.npz dan results/k1-duplikat.json. Keluaran results/k2d-skor-interval.json.

1. Skor interval (Gneiting dan Raftery 2007) untuk interval terkalibrasi conformal, dipotong ke [0, 90]:
   IS = (atas - bawah) + (2/alpha) * jarak acuan ke interval. Sudut acuan berada di [0, 90], sehingga
   pemotongan tidak mengubah suku hukuman. Lebih kecil lebih baik.
2. Lebar pada cakupan yang disamakan: kuantil (1 - alpha) dari |e|/skor dihitung PADA DATA UJI, per
   seed dan lipatan, sehingga setiap skor mencakup proporsi yang sama. Ini diagnostik orakel, bukan
   metode prediksi, dan memakai galat uji.
Selisih terhadap lebar konstan dengan CI bootstrap klaster pasien 90% dan 95%, pada himpunan asli dan
himpunan tanpa citra bertaut (ambang 20 inlier).
"""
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
import scripts.k1_analisis as A  # noqa: E402
import scripts.k1_sensitivitas as S  # noqa: E402
from scripts.k1_cache import RENCANA  # noqa: E402

SK = ("konstan", "ternormalisasi", "pasangan_tetap", "deviasi", "keparahan")


def kuantil_uji(r, w, alpha):
    """kuantil empiris ke-ceil(n(1-alpha)) dari r, tanpa dan dengan bobot bootstrap (B, n)."""
    n = len(r); o = np.argsort(r); rs = r[o]
    q0 = rs[int(np.ceil(n * (1 - alpha))) - 1]
    cw = np.cumsum(w[:, o], 1); k = np.ceil(w.sum(1) * (1 - alpha))
    return q0, rs[(cw >= k[:, None]).argmax(1)]


def satu_lengan(l, alpha):
    acc = {nm: np.zeros(4) for nm in SK}; ACC = {nm: [np.zeros(A.B) for _ in range(4)] for nm in SK}
    for nm in SK:
        for s in RENCANA[l]:
            for f in range(5):
                uk, uu = A.SKOR[nm](l, s, f, "kalibrasi"), A.SKOR[nm](l, s, f, "uji")
                sc = A.g(l, s, f, "kalibrasi", "err") / uk
                n = len(sc); k = int(np.ceil((n + 1) * (1 - alpha)))
                q0 = np.sort(sc)[k - 1]; qB = A.qb(sc, A.WB[f, "kalibrasi"], alpha)
                eu, yh, w = A.g(l, s, f, "uji", "err"), A.g(l, s, f, "uji", "yh"), A.WB[f, "uji"]
                kl = lambda h: np.minimum(yh + h, 90.0) - np.maximum(yh - h, 0.0)  # noqa: E731
                isk = lambda h: kl(h) + (2 / alpha) * np.maximum(eu - h, 0.0)  # noqa: E731
                h0, hB = q0 * uu, qB[:, None] * uu[None]
                m0, mB = kuantil_uji(eu / uu, w, alpha)
                g0, gB = m0 * uu, mB[:, None] * uu[None]
                for j, (x0, xB) in enumerate(((isk(h0), isk(hB)), (kl(g0), kl(gB)), (eu <= g0, eu[None] <= gB))):
                    acc[nm][j] += x0.sum(); ACC[nm][j] += (w * xB).sum(1)
                acc[nm][3] += len(eu); ACC[nm][3] += w.sum(1)
    out = {}
    for nm in SK:
        a, b = acc[nm], ACC[nm]
        out[nm] = {"skor_interval": [round(float(a[0] / a[3]), 2), [round(x, 2) for x in A.ci(b[0] / b[3])]],
                   "lebar_cakupan_sama": [round(float(a[1] / a[3]), 2), [round(x, 2) for x in A.ci(b[1] / b[3])]],
                   "cakupan_sama": round(float(a[2] / a[3]), 4)}
        if nm != "konstan":
            k0, K0 = acc["konstan"], ACC["konstan"]
            for j, kunci in ((0, "skor_interval"), (1, "lebar_cakupan_sama")):
                d = b[j] / b[3] - K0[j] / K0[3]
                out[nm][kunci + "-konstan"] = {"T": round(float(a[j] / a[3] - k0[j] / k0[3]), 2),
                                               "ci90": [round(x, 2) for x in A.ci(d, 90)], "ci95": [round(x, 2) for x in A.ci(d)]}
    return out


def main():
    has = {}
    from scripts.k1_cache import PUTARAN
    # k1u: klaster komponen audit sudah dipasang oleh k1_analisis; varian bersih tidak relevan
    for v in (("asli", "bersih_pasien20") if PUTARAN == "k1" else ("asli",)):
        if PUTARAN == "k1":
            S.pasang(*S.varian()[v])
        has[v] = {"n_uji": int(A.NU.sum()), **{str(al): {l: satu_lengan(l, al) for l in A.LENGAN} for al in (0.1, 0.05)}}
    (_hasil() / "k2d-skor-interval.json").write_text(json.dumps(has, indent=1, ensure_ascii=False) + "\n")
    for v in has:
        for al in ("0.1", "0.05"):
            for l in A.LENGAN:
                r = has[v][al][l]
                print(v, al, l, "IS", {k: r[k]["skor_interval"][0] for k in SK},
                      "sama", {k: r[k]["lebar_cakupan_sama"][0] for k in SK}, "cak", {k: r[k]["cakupan_sama"] for k in SK})


if __name__ == "__main__":
    main()
