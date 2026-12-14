"""X5 -- apakah skor ketidakpastian yang memperhitungkan operator maksimum mengalahkan lebar konstan?

    conda run -n skoliosis python -I scripts/x5_skor_alternatif.py --proses 12

RANCANGAN (ditetapkan sebelum X5 dilihat; sesudah X1-X4)

  Skor u per citra, semuanya tersedia saat inferensi (tanpa acuan):
    konstan     u = 1 (patokan E4)
    sd_mc       sd sudut utama Monte Carlo (naskah)
    sd_tetap    sqrt(tau_i^2 + tau_j^2), pasangan argmax mu-hat, analitik (X2)
    sd_identitas  sqrt(sd_tetap^2 + var_pil), var_pil = varians atas cuplikan
                dari (theta_maks_cuplikan - theta_cuplikan(pasangan mu-hat)),
                yaitu komponen pemilihan pasangan
    keparahan   u = y_hat + 10 derajat (galat naik dengan keparahan, X3/X4;
                offset 10 dipilih a priori = 2x galat ukur klinis 5 derajat)
  Ukuran
    (1) rho(u, |galat utama|), subset gabung (150) dan uji (50), CI bootstrap
        citra; plafon kalibrasi sempurna untuk u.
    (2) Conformal ternormalisasi |y - y_hat| / u, kalibrasi 100, uji 50,
        alpha = 0,10 dan 0,05, per seed; PICP, MPIW, cakupan per tertil
        keparahan acuan (uji). Selisih MPIW tiap skor - konstan, bootstrap
        citra uji (B = 2000) dengan q tetap; tambahan bootstrap ganda
        (ulang kalibrasi dan uji, fit ulang q, B = 1000) untuk keparahan
        dan sd_tetap.
    Sensitivitas (eksploratif): offset keparahan 5 dan 20.
  Lengan: lima lengan Linux bercache, lima seed.
Keluaran: results/x5-skor-alternatif.json
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from scripts.x_bersama import (  # noqa: E402
    DEG, LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, muat, rho_baris, rng_citra,
    vektor_kemiringan)
from scripts.x3_mekanisme_pembalikan import sudut_pasangan  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN  # noqa: E402

import numpy as np  # noqa: E402

T5 = AKAR / "results" / "t5t7"
SKOR = ("konstan", "sd_mc", "sd_tetap", "sd_identitas", "keparahan")
SENS = ("keparahan_off5", "keparahan_off20")


def satu(tugas):
    lengan, seed = tugas
    d = muat(lengan, seed)
    n = len(d["nama"])
    o = {k: np.zeros(n) for k in ("sd_mc", "sd_tetap", "sd_identitas")}
    gen = rng_citra(seed)
    for i in range(n):
        vp = vektor_kemiringan(d["pred_asli"][i])
        L = np.linalg.norm(vp, axis=-1)
        nrm = np.stack([-vp[:, 1], vp[:, 0]], -1) / L[:, None]
        M = np.asarray(d["balik"][i])[:, :2]
        sg = np.abs(d["sigma"][i])
        C = np.einsum("ab,jb,cb->jac", M, sg ** 2, M)
        Cv = 0.25 * C.reshape(17, 4, 2, 2).sum(1)
        tau = np.sqrt(np.einsum("va,vab,vb->v", nrm, Cv, nrm)) / L * DEG
        th = sudut_pasangan(vp)
        k = int(np.argmax(th))
        from scripts.x3_mekanisme_pembalikan import IU
        sdt = float(np.sqrt(tau[IU[0][k]] ** 2 + tau[IU[1][k]] ** 2))
        rng = next(gen)
        e = rng.standard_normal((T_CUPLIKAN, 68, 2))
        kan = d["mu"][i][None] + sg[None] * e
        asli = T.terapkan_titik(d["balik"][i], kan.reshape(-1, 2)).reshape(-1, 68, 2)
        r = cobb_angles_batch(asli, float(d["tinggi"][i]))
        thc = sudut_pasangan(vektor_kemiringan(asli))
        sel = thc.max(1) - thc[:, k]
        o["sd_mc"][i] = r["main"].std(ddof=1)
        o["sd_tetap"][i] = sdt
        o["sd_identitas"][i] = np.sqrt(sdt ** 2 + sel.var(ddof=1))
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed))).read_text())
                     ["per_citra"]["sd_mc"])[:, 0]
    cek = float(np.abs(o["sd_mc"][100:] - ref).max())
    yh = d["sudut_pred"][:, 0]
    o["konstan"] = np.ones(n)
    o["keparahan"] = yh + 10.0
    o["keparahan_off5"] = yh + 5.0
    o["keparahan_off20"] = yh + 20.0
    return lengan, seed, o, yh, d["sudut_acuan"][:, 0], cek


def q_conf(r, alpha):
    n = r.shape[-1]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(r, axis=-1)[..., k - 1]


def plafon(sd, rng, R=1000):
    z = np.abs(rng.standard_normal((R,) + sd.shape)) * sd[None]
    return float(rho_baris(np.broadcast_to(sd, z.shape), z).mean(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proses", type=int, default=12)
    a = ap.parse_args()
    with Pool(a.proses) as p:
        mentah = p.map(satu, [(l, s) for l in LENGAN for s in SEED])
    cek = max(m[5] for m in mentah)
    print("Pemeriksaan sd_mc uji vs naskah: %.2e" % cek)
    if cek > 1e-9:
        raise SystemExit(1)
    per = {}
    for l, s, o, yh, ac, _ in mentah:
        per.setdefault(l, {})[s] = (o, yh, ac)
    rng = np.random.default_rng(20261122)
    hasil = {"lengan": {}}
    semua = SKOR + SENS
    for l in LENGAN:
        U = {k: np.stack([per[l][s][0][k] for s in SEED]) for k in semua}  # 5,150
        yh = np.stack([per[l][s][1] for s in SEED]); ac = np.stack([per[l][s][2] for s in SEED])
        g = np.abs(yh - ac)
        hl = {"peringkat": {}, "conformal": {}}
        for sub, sl in SUBSET.items():
            idx = indeks_bootstrap(sl.stop - sl.start)
            hl["peringkat"][sub] = {
                k: dict(T_ci(U[k][:, sl], g[:, sl], idx),
                        plafon=round(plafon(U[k][:, sl], rng), 4))
                for k in semua if k != "konstan"}
        # conformal 100 / 50
        kal, uji = slice(0, 100), slice(100, 150)
        idx_u = indeks_bootstrap(50)
        rb = np.random.default_rng(20261123)
        ter_q = np.percentile(ac[:, uji], [33.3, 66.7])
        for alpha in (0.10, 0.05):
            ha = {}
            lebar = {}
            for k in semua:
                q = q_conf(g[:, kal] / U[k][:, kal], alpha)               # (5,)
                w = 2 * q[:, None] * U[k][:, uji]                          # 5,50
                tut = g[:, uji] <= q[:, None] * U[k][:, uji]
                acu = ac[:, uji]
                ter = {}
                for nm, m in (("ringan", acu <= ter_q[0]),
                              ("sedang", (acu > ter_q[0]) & (acu <= ter_q[1])),
                              ("berat", acu > ter_q[1])):
                    ter[nm] = {"picp": round(float(tut[m].mean()), 3),
                               "mpiw": round(float(w[m].mean()), 2)}
                lebar[k] = w
                ha[k] = {"picp": round(float(tut.mean()), 4),
                         "mpiw": round(float(w.mean()), 3), "tertil": ter}
            for k in semua:
                if k == "konstan":
                    continue
                dlt = (lebar[k] - lebar["konstan"]).mean(0)                # 50
                bs = dlt[idx_u].mean(1)
                ha[k]["selisih_mpiw_vs_konstan"] = {
                    "T": round(float(dlt.mean()), 3),
                    "ci95_uji": [round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])]}
            # bootstrap ganda: ulang kal dan uji, fit ulang q
            for k in ("keparahan", "sd_tetap", "sd_mc"):
                out = np.empty(1000)
                for b in range(1000):
                    ik = rb.integers(0, 100, 100); iu = 100 + rb.integers(0, 50, 50)
                    w = {}
                    for kk in (k, "konstan"):
                        q = q_conf(g[:, ik] / U[kk][:, ik], alpha)
                        w[kk] = (2 * q[:, None] * U[kk][:, iu]).mean()
                    out[b] = w[k] - w["konstan"]
                ha[k]["selisih_mpiw_vs_konstan"]["ci95_ganda"] = [
                    round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]
                ha[k]["selisih_mpiw_vs_konstan"]["P_lebih_lebar"] = round(float((out > 0).mean()), 3)
            hl["conformal"][str(alpha)] = ha
        hasil["lengan"][l] = hl
    for l in LENGAN:
        h = hasil["lengan"][l]
        print("== %s" % l)
        for k, v in h["peringkat"]["gabung"].items():
            print("   rho %-16s %+.3f %s plafon %+.3f" % (k, v["T"], v["ci95"], v["plafon"]))
        for alpha in ("0.1", "0.05"):
            for k, v in h["conformal"][alpha].items():
                s = v.get("selisih_mpiw_vs_konstan", {})
                print("   a=%s %-16s PICP %.3f MPIW %6.2f  d %s  tertil %s"
                      % (alpha, k, v["picp"], v["mpiw"],
                         "%+.2f %s %s" % (s["T"], s["ci95_uji"], s.get("ci95_ganda", "")) if s else "",
                         " ".join("%s %.2f/%.1f" % (nm, t["picp"], t["mpiw"]) for nm, t in v["tertil"].items())))
    out = AKAR / "results" / "x5-skor-alternatif.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
