"""K2e -- memisahkan bias dari dependensi pada skor residual donor. PASCA-HOC (revisi 4).

    conda run -n skoliosis python scripts/k2e_bias_dependensi.py
Butuh cache K1, landmark acuan AASCE lokal, dan results/e1-cache/k1/ukur.npz.
Keluaran results/k2e-bias-dependensi.json (tanpa data per citra).

Skor donor pada k1_ukur.py (sdz) menarik residual ternormalisasi Z = e / sigma-hat dari citra kalibrasi
lipatan yang sama, utuh per citra; tarikan itu membawa bias bersama (rerata Z) dan dependensi antarkoordinat.
Di sini empat versi memakai indeks donor yang sama (desain faktorial 2 x 2):
  penuh        Z donor utuh                        bias ya,    dependensi ya   (ulang sdz)
  terpusat     Z - rerata Z donor, utuh            bias tidak, dependensi ya
  acak         tiap koordinat dari donor sendiri   bias ya,    dependensi tidak
  terpusat_acak                                    bias tidak, dependensi tidak
Versi terpusat diskalakan dengan satu faktor per lipatan agar RMS Z sama dengan versi penuh, sehingga dosis
tetap. Korelasi peringkat sebaran sudut utama dengan galat nyata dibandingkan antarversi dan dengan derau
saling bebas sigma-hat (sd), dengan bootstrap klaster pasien pada himpunan asli dan tanpa citra bertaut.
"""
from __future__ import annotations
import json
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402


def _hasil():
    from scripts.k1_cache import HASIL
    HASIL.mkdir(parents=True, exist_ok=True)
    return HASIL
from scripts.k1_cache import KE, RENCANA  # noqa: E402
from scripts.x_bersama import acuan_asli, maju  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402

N = 1000
VERSI = ("penuh", "terpusat", "acak", "terpusat_acak")
LG = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]


def satu(tugas):
    l, s, f = tugas
    c = np.load(KE / ("%s-seed%d-k%d.npz" % (l, s, f)))
    Z = np.stack([(c["kalibrasi_mu"][i] - T.terapkan_titik(maju(c["kalibrasi_balik"][i]), acuan_asli(str(nm))))
                  / np.abs(c["kalibrasi_sigma"][i]) for i, nm in enumerate(c["kalibrasi_nama"])])
    Zc = Z - Z.mean(0, keepdims=True)
    Zc = Zc * np.sqrt((Z ** 2).mean() / (Zc ** 2).mean())
    n = len(c["uji_nama"]); o = {v: np.zeros(n) for v in VERSI}
    for i in range(n):
        rng = np.random.default_rng([7, LG.index(l), s, f, i])
        sg = np.abs(c["uji_sigma"][i]); t = float(c["uji_tinggi"][i]); bl = c["uji_balik"][i]
        idx = rng.integers(0, len(Z), N)
        ida = rng.integers(0, len(Z), (N, 68, 2))
        jj, kk = np.meshgrid(np.arange(68), np.arange(2), indexing="ij")
        for v in VERSI:
            zz = Zc if v.startswith("terpusat") else Z
            e = zz[ida, jj[None], kk[None]] if v.endswith("acak") else zz[idx]
            x = c["uji_mu"][i][None] - e * sg
            q = T.terapkan_titik(bl, x.reshape(-1, 2)).reshape(-1, 68, 2)
            o[v][i] = cobb_angles_batch(q, t)["main"].std(ddof=1)
    return l, s, f, o, [str(x) for x in c["uji_nama"]]


def main():
    tugas = [(l, s, f) for l in LG for s in RENCANA[l] for f in range(5)]
    with Pool(20) as p:
        hasil = p.map(satu, tugas, chunksize=1)
    import scripts.k1_analisis as A
    import scripts.k1_sensitivitas as S
    for l, s, f, o, nm in hasil:
        assert nm == [str(x) for x in S.U0["%s|%d|%d|uji|nama" % (l, s, f)]]
        for v in VERSI:
            S.U0["%s|%d|%d|uji|bd_%s" % (l, s, f, v)] = o[v]
    has = {}
    from scripts.k1_cache import PUTARAN
    # k1u: klaster komponen audit sudah dipasang oleh k1_analisis; varian bersih tidak relevan
    for var in (("asli", "bersih_pasien20") if PUTARAN == "k1" else ("asli",)):
        if PUTARAN == "k1":
            S.pasang(*S.varian()[var])
        r = {"n_uji": int(A.NU.sum())}
        for l in LG:
            b0 = A.stat(l, "sd", "err"); z0 = A.stat(l, "sdz", "err"); x = {}
            st = {v: A.stat(l, "bd_" + v, "err") for v in VERSI}
            for v in VERSI:
                x[v] = {"rho": [round(st[v][0], 3), A.ci(st[v][1])],
                        "minus_bebas": [round(st[v][0] - b0[0], 3), A.ci(st[v][1] - b0[1])]}
            # efek utama faktorial (rerata dua sel), dengan CI berpasangan
            bias = ((st["penuh"][0] + st["acak"][0]) - (st["terpusat"][0] + st["terpusat_acak"][0])) / 2
            bias_b = ((st["penuh"][1] + st["acak"][1]) - (st["terpusat"][1] + st["terpusat_acak"][1])) / 2
            dep = ((st["penuh"][0] + st["terpusat"][0]) - (st["acak"][0] + st["terpusat_acak"][0])) / 2
            dep_b = ((st["penuh"][1] + st["terpusat"][1]) - (st["acak"][1] + st["terpusat_acak"][1])) / 2
            x["efek_bias"] = [round(bias, 3), A.ci(bias_b)]
            x["efek_dependensi"] = [round(dep, 3), A.ci(dep_b)]
            x["bebas"] = round(b0[0], 3); x["sdz_ukur"] = round(z0[0], 3)
            r[l] = x
        has[var] = r
    (_hasil() / "k2e-bias-dependensi.json").write_text(json.dumps(has, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(has, indent=1))


if __name__ == "__main__":
    main()
