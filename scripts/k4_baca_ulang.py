"""K4 -- hasil baca ulang (pasca-hoc, 13 Des 2026; jawaban atas review LeapSpace).

    K1_PUTARAN=k1u conda run -n skoliosis python scripts/k4_baca_ulang.py

Pertanyaan: bila klinisi membaca ulang sebagian citra dengan skor tertinggi, berapa bagian
galat besar sudut utama yang tertangkap? Definisi berikut di-commit SEBELUM angkanya dihitung
dan tidak diubah sesudahnya; hasil dilaporkan apa pun arahnya.

  anggaran  10, 20, 30% citra uji, dipilih DI DALAM tiap lipatan (satu lipatan = satu jaringan);
            citra di batas anggaran masuk sebagian, sehingga pemilihan acak menangkap tepat
            sebesar anggaran
  galat     besar bila |galat sudut utama| > 10 derajat (utama) dan > 5 derajat (sekunder)
  skor      sd = sebaran terambat sudut resmi; yh = sudut prediksi; err = urutan sempurna (batas)
  tangkap   jumlah galat besar terpilih / jumlah galat besar, dihimpun atas lima lipatan
  selisih   MAE citra terpilih - MAE semua citra, dihimpun dengan cara yang sama
  titik     rerata atas seed; CI persentil 95% dari 4000 resampling klaster yang sama dengan
            analisis utama (bobot WB), tanpa koreksi multiplisitas
  pasangan  tangkap(yh) - tangkap(sd) pada resampling yang sama
Interval ternormalisasi berurutan sama dengan sd di dalam lipatan; lebar konstan tidak memberi
urutan, jadi setara dengan pemilihan acak.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
from scripts.k1_analisis import B, LENGAN, RENCANA, WB, ci, g  # noqa: E402
from scripts.k1_cache import PUTARAN  # noqa: E402

ANGGARAN = (0.1, 0.2, 0.3)
AMBANG = (10.0, 5.0)
SKOR = ("sd", "yh", "err")


def terpilih(skor, w, b):
    """Bobot terpilih (R,n): skor tertinggi dulu sampai b x jumlah bobot, batasnya pecahan."""
    o = np.argsort(-skor, kind="stable"); ws = w[:, o]
    sisa = b * w.sum(1, keepdims=True) - (np.cumsum(ws, 1) - ws)
    t = np.empty_like(ws); t[:, o] = np.clip(sisa, 0, ws)
    return t


def ukur(l, skor, b):
    """{ukuran: (R,)} rerata atas seed; baris 0 = data asli, baris 1..B = resampling."""
    keluar = {}
    for s in RENCANA[l]:
        n = {}
        for f in range(5):
            e = g(l, s, f, "uji", "err")
            w = np.vstack([np.ones((1, len(e))), WB[f, "uji"].astype(float)])
            t = terpilih(g(l, s, f, "uji", skor), w, b)
            for k, v in [("t", t.sum(1)), ("w", w.sum(1)), ("te", t @ e), ("we", w @ e)]:
                n[k] = n.get(k, 0) + v
            for a in AMBANG:
                n["tb%g" % a] = n.get("tb%g" % a, 0) + t @ (e > a)
                n["wb%g" % a] = n.get("wb%g" % a, 0) + w @ (e > a)
        r = {"tangkap%g" % a: n["tb%g" % a] / n["wb%g" % a] for a in AMBANG}
        r["selisih_MAE"] = n["te"] / n["t"] - n["we"] / n["w"]
        r.update({"prevalensi%g" % a: n["wb%g" % a] / n["w"] for a in AMBANG})
        for k, v in r.items():
            keluar.setdefault(k, []).append(v)
    return {k: np.mean(v, 0) for k, v in keluar.items()}


def ringkas(v):
    return [round(float(v[0]), 4), ci(v[1:])]


def main():
    has = {"putaran": PUTARAN, "B": B, "status": "pasca-hoc", "lengan": {}}
    for l in LENGAN:
        has["lengan"][l] = {}
        for b in ANGGARAN:
            u = {k: ukur(l, k, b) for k in SKOR}
            d = {k: {m: ringkas(v) for m, v in u[k].items() if not m.startswith("prev")} for k in SKOR}
            d["yh-sd"] = {m: ringkas(u["yh"][m] - u["sd"][m]) for m in u["sd"] if not m.startswith("prev")}
            d["prevalensi"] = {m: ringkas(u["sd"][m]) for m in u["sd"] if m.startswith("prev")}
            has["lengan"][l]["%g" % b] = d
    ke = AKAR / "results" / ("k1u/k4-baca-ulang.json" if PUTARAN == "k1u" else "k4-baca-ulang.json")
    ke.write_text(json.dumps(has, indent=1) + "\n")
    for l, v in has["lengan"].items():
        for b, d in v.items():
            print(l, b, {k: d[k]["tangkap10"] for k in (*SKOR, "yh-sd")}, d["sd"]["selisih_MAE"])


if __name__ == "__main__":
    # periksa pemilih tanpa data nyata: skor acak menangkap sebesar anggaran, bobot terpilih tepat
    r = np.random.default_rng(0); w = r.integers(0, 3, (2000, 90)).astype(float); x = r.random(90)
    t = terpilih(x, w, 0.2)
    assert np.allclose(t.sum(1), 0.2 * w.sum(1)) and (t <= w).all() and (t >= 0).all()
    m = np.mean([(terpilih(r.random(90), np.ones((1, 90)), 0.2)[0] * (np.arange(90) < 25)).sum() / 25 for _ in range(4000)])
    assert abs(m - 0.2) < 0.01
    main()
