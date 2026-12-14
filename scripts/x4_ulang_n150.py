"""X4 -- ukuran keadaptifan naskah dihitung ulang pada 150 citra yang tidak dilatih.

    conda run -n skoliosis python -I scripts/x4_ulang_n150.py --proses 12

Korelasi peringkat tidak butuh pemisahan kalibrasi/uji conformal, jadi 100
citra kalibrasi (tidak pernah dipakai melatih) dapat ikut. Untuk tiap sudut
(utama, atas, bawah) dan rerata tiga:
  rho(sd_mc, galat) dengan CI bootstrap citra, uji (50) dan gabung (150)
  plafon kalibrasi sempurna rho(sd, |N(0, sd^2)|) dan rasio rho / plafon
  rho(sd_mc, keparahan), rho(galat, keparahan)
Hanya lengan Linux bercache (dasar, plafon, p-resnet, m-dropout, m-ensemble);
bobot Windows `seed*` tidak tersedia lagi (manifest).
Keluaran: results/x4-ulang-n150.json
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
    LENGAN, SEED, SUBSET, T_ci, indeks_bootstrap, rho_baris, CACHE)
from src.uncertainty.propagate import T_CUPLIKAN, cuplik_sudut  # noqa: E402

import numpy as np  # noqa: E402

T5 = AKAR / "results" / "t5t7"
SUDUT = ("utama", "atas", "bawah")


def satu(tugas):
    lengan, seed = tugas
    c = np.load(CACHE / ("%s-seed%d.npz" % (lengan, seed)))
    sd, pred, ac, cab = [], [], [], []
    for bag, benih in (("kalibrasi", seed), ("uji", seed + 1000)):
        rng = np.random.default_rng(benih)
        for i in range(len(c[bag + "_tinggi"])):
            cup, _ = cuplik_sudut(c[bag + "_mu"][i], c[bag + "_sigma"][i], c[bag + "_balik"][i],
                                  c[bag + "_tinggi"][i], n=T_CUPLIKAN, rng=rng)
            sd.append(cup.std(0, ddof=1))
        pred.append(c[bag + "_sudut_pred"]); ac.append(c[bag + "_sudut_acuan"])
        cab.append(c[bag + "_cabang"])
    sd = np.array(sd)
    ref = np.asarray(json.loads((T5 / ("%s-seed%d.json" % (lengan, seed))).read_text())
                     ["per_citra"]["sd_mc"])
    return (lengan, seed, sd, np.concatenate(pred), np.concatenate(ac),
            float(np.abs(sd[100:] - ref).max()), np.concatenate(cab))


def plafon(sd, rng, R=2000):
    z = np.abs(rng.standard_normal((R,) + sd.shape)) * sd[None]
    r = rho_baris(np.broadcast_to(sd, z.shape), z).mean(-1)
    return float(r.mean()), [float(x) for x in np.percentile(r, [2.5, 97.5])]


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
    for l, s, sd, pr, ac, _, cb in mentah:
        per.setdefault(l, {})[s] = (sd, pr, ac, cb)
    rng = np.random.default_rng(20261119)
    hasil = {"lengan": {}}
    for l in LENGAN:
        hl = {}
        for sub, sl in SUBSET.items():
            idx = indeks_bootstrap(sl.stop - sl.start)
            sd = np.stack([per[l][s][0][sl] for s in SEED])
            pr = np.stack([per[l][s][1][sl] for s in SEED])
            ac = np.stack([per[l][s][2][sl] for s in SEED])
            g = np.abs(pr - ac)
            h = {}
            for j, nm in enumerate(SUDUT + ("tiga",)):
                x = sd.mean(-1) if nm == "tiga" else sd[..., j]
                y = g.mean(-1) if nm == "tiga" else g[..., j]
                kp = ac[..., 0] if nm == "tiga" else ac[..., j]
                r = T_ci(x, y, idx)
                pm, pci = plafon(x, rng)
                h[nm] = {"rho_sd_galat": r, "plafon": round(pm, 4),
                         "plafon_p2_5_p97_5": [round(v, 4) for v in pci],
                         "rasio_terhadap_plafon": round(r["T"] / pm, 3),
                         "rho_sd_keparahan": T_ci(x, kp, idx),
                         "rho_galat_keparahan": T_ci(y, kp, idx)}
            # Eksploratif (ditambahkan sesudah melihat sudut bawah): per cabang
            # prediksi titik. Cabang C (0): atas/bawah = sudut terhadap vertebra
            # ujung tetap 0/16, tanpa maksimum kedua; cabang S: maksimum bersegmen.
            if sub == "gabung":
                cb = np.stack([per[l][s][3][sl] for s in SEED])
                pc = {}
                for nm_c, m in (("C", cb == 0), ("S", cb != 0)):
                    pc[nm_c] = {"n_rerata": round(float(m.sum(1).mean()), 1)}
                    for j, nm in enumerate(SUDUT):
                        rr = [rho_baris(sd[k, m[k], j][None], g[k, m[k], j][None])[0]
                              for k in range(len(SEED)) if m[k].sum() >= 10]
                        pc[nm_c][nm] = round(float(np.mean(rr)), 4) if rr else None
                h["per_cabang_eksploratif"] = pc
            hl[sub] = h
        hasil["lengan"][l] = hl
    for l in LENGAN:
        for sub in SUBSET:
            print("== %s %s" % (l, sub))
            for nm, h in hasil["lengan"][l][sub].items():
                if nm == "per_cabang_eksploratif":
                    print("   per cabang:", h)
                    continue
                r = h["rho_sd_galat"]
                print("   %-6s rho %+.3f [%+.3f,%+.3f]  plafon %+.3f  rasio %+.2f | sd~kep %+.3f  galat~kep %+.3f"
                      % (nm, r["T"], *r["ci95"], h["plafon"], h["rasio_terhadap_plafon"],
                         h["rho_sd_keparahan"]["T"], h["rho_galat_keparahan"]["T"]))
    out = AKAR / "results" / "x4-ulang-n150.json"
    out.write_text(json.dumps(hasil, indent=1, ensure_ascii=False) + "\n")
    print("ditulis", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
