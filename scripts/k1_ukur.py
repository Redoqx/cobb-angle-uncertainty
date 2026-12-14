"""K1/K3 -- ukuran per citra dari cache K1. Keluaran: results/e1-cache/k1/ukur.npz (tanpa landmark).

Per lengan-seed-lipatan-bagian (kalibrasi, uji):
  sd      sd sudut utama, derau diagonal sigma-hat (jalur naskah)
  dev     E|sudut cuplikan - sudut titik|
  tetap   sd sudut pasangan P (argmax pada prediksi), cuplikan yang sama
  ganti   laju ganti pasangan; infl rerata cuplikan - titik
  sd04    seperti sd, k = 0,4
  sdkons  sd dengan sigma = rerata sigma-hat seluruh kalibrasi lipatan itu
  sdor    sd dengan |e| sebenarnya per koordinat, dosis RMS disamakan; tetapor idem pasangan tetap
  yh, ac, err, err_t (galat pasangan tetap), kem, pil (suku dekomposisi), beda
K3 (hanya bagian uji; donor = citra KALIBRASI lipatan sama):
  sdz,devz,tetapz  residual penuh donor / sigma-hat donor x sigma-hat citra ini
  sdr,devr,tetapr  residual penuh donor mentah (homoskedastik, struktur bersama)
Tiap donor memuat bias dan korelasi antar-vertebra sebenarnya.
"""
from __future__ import annotations
import argparse
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from scripts.x_bersama import DEG, acuan_asli, maju, vektor_kemiringan  # noqa: E402
from scripts.k1_cache import KE, RENCANA  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.data.dataset import DIR_TXT  # noqa: E402
from src.geometry.cobb_batch import cobb_angles_batch  # noqa: E402
import numpy as np  # noqa: E402

IU = np.triu_indices(17, 1)
N = 1000


@lru_cache(maxsize=1)
def SUDUT():
    """Sudut utama acuan dari angles.csv AASCE lokal (dipakai bila cache tidak memuatnya)."""
    nm = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
    return dict(zip(nm, np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")[:, 0]))


def sp(v):
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.arccos(np.clip(u @ np.swapaxes(u, -1, -2), 0, 1))[..., IU[0], IU[1]] * DEG


def satu(tugas):
    l, s, f = tugas
    c = np.load(KE / ("%s-seed%d-k%d.npz" % (l, s, f)))
    res = {}
    D = {}
    for bag in ("kalibrasi", "uji"):
        nm = [str(x) for x in c[bag + "_nama"]]
        mu, sg, bl = c[bag + "_mu"], np.abs(c[bag + "_sigma"]), c[bag + "_balik"]
        ref = [acuan_asli(n) for n in nm]
        e = np.stack([mu[i] - T.terapkan_titik(maju(bl[i]), ref[i]) for i in range(len(nm))])
        # periksa: galat px = cache
        if bag + "_galat_px" in c:              # paket reviewer tidak memuat besaran dari acuan
            g = np.array([np.linalg.norm(T.terapkan_titik(bl[i], mu[i]) - ref[i], axis=-1).mean() for i in range(len(nm))])
            assert np.abs(g - c[bag + "_galat_px"]).max() < 1e-6
        D[bag] = dict(nm=nm, mu=mu, sg=sg, bl=bl, e=e, ref=ref)
    kons = D["kalibrasi"]["sg"].mean((0, 1, 2))
    Z = (D["kalibrasi"]["e"] / D["kalibrasi"]["sg"])
    Er = D["kalibrasi"]["e"]
    for bag in ("kalibrasi", "uji"):
        d = D[bag]; n = len(d["nm"])
        kk = ["sd", "dev", "tetap", "ganti", "infl", "sd04", "sdkons", "sdor", "tetapor", "yh", "ac",
              "err", "err_t", "kem", "pil", "beda", "seri"] + (["sdz", "devz", "tetapz", "sdr", "devr", "tetapr"] if bag == "uji" else [])
        o = {k: np.zeros(n) for k in kk}
        for i in range(n):
            rng = np.random.default_rng([["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"].index(l), s, f, i, bag == "uji"])
            p0 = T.terapkan_titik(d["bl"][i], d["mu"][i]); t = float(c[bag + "_tinggi"][i])
            a0 = sp(vektor_kemiringan(p0)); k = int(a0.argmax())
            aR = sp(vektor_kemiringan(d["ref"][i])); kr = int(aR.argmax())
            yh, ac = float(c[bag + "_sudut_pred"][i, 0]), float(c[bag + "_sudut_acuan"][i, 0] if bag + "_sudut_acuan" in c else SUDUT()[d["nm"][i]])
            o["yh"][i], o["ac"][i], o["err"][i] = yh, ac, abs(yh - ac)
            o["err_t"][i] = abs(a0[k] - aR[k]); o["kem"][i] = a0[k] - aR[k]
            o["pil"][i] = aR[k] - aR[kr]; o["beda"][i] = k != kr
            def jalan(e):
                x = d["mu"][i][None] + e
                q = T.terapkan_titik(d["bl"][i], x.reshape(-1, 2)).reshape(-1, 68, 2)
                m = cobb_angles_batch(q, t)["main"]
                return m, sp(vektor_kemiringan(q))
            eps = rng.standard_normal((N, 68, 2))
            m, a = jalan(d["sg"][i] * eps)
            o["sd"][i], o["dev"][i], o["tetap"][i] = m.std(ddof=1), np.abs(m - yh).mean(), a[:, k].std(ddof=1)
            o["ganti"][i], o["infl"][i] = (a.argmax(1) != k).mean(), m.mean() - yh
            o["seri"][i] = (a0 >= a0[k] - o["tetap"][i]).sum()
            o["sd04"][i] = jalan(0.4 * d["sg"][i] * eps)[0].std(ddof=1)
            o["sdkons"][i] = jalan(kons * eps)[0].std(ddof=1)
            so = np.abs(d["e"][i]); so = so * np.sqrt((d["sg"][i] ** 2).mean() / (so ** 2).mean())
            m, a = jalan(so * eps)
            o["sdor"][i], o["tetapor"][i] = m.std(ddof=1), a[:, k].std(ddof=1)
            if bag == "uji":
                idx = rng.integers(0, len(Z), N)
                # mu_hat - e: tarikan kebenaran (konvensi e = mu - acuan)
                m, a = jalan(-Z[idx] * d["sg"][i])
                o["sdz"][i], o["devz"][i], o["tetapz"][i] = m.std(ddof=1), np.abs(m - yh).mean(), a[:, k].std(ddof=1)
                m, a = jalan(-Er[idx])
                o["sdr"][i], o["devr"][i], o["tetapr"][i] = m.std(ddof=1), np.abs(m - yh).mean(), a[:, k].std(ddof=1)
        res[bag] = o
        res[bag + "_nama"] = np.array(d["nm"])
    return l, s, f, res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--proses", type=int, default=20)
    a = ap.parse_args()
    tugas = [(l, s, f) for l in RENCANA for s in RENCANA[l] for f in range(5)]
    simpan = {}
    with Pool(a.proses) as p:
        for l, s, f, r in p.imap_unordered(satu, tugas):
            for bag in ("kalibrasi", "uji"):
                simpan["%s|%d|%d|%s|nama" % (l, s, f, bag)] = r[bag + "_nama"]
                for k, v in r[bag].items():
                    simpan["%s|%d|%d|%s|%s" % (l, s, f, bag, k)] = v
    np.savez_compressed(KE / "ukur.npz", **simpan)


if __name__ == "__main__":
    main()
