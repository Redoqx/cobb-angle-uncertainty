"""K1 -- inferensi konfirmatori (docs/k1-protokol-konfirmatori.md).

    conda run -n skoliosis python scripts/k1_analisis.py
Masukan results/e1-cache/k1/ukur.npz; keluaran results/k1-konfirmatori.json.
Bootstrap klaster pasien: bobot poisson-multinomial per PASIEN, di dalam lipatan
uji; bobot yang sama dipakai saat pasien itu menjadi kalibrasi lipatan lain.
Peringkat berbobot (mid-rank) memberi Spearman bootstrap tanpa perulangan.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import os  # noqa: E402
from scripts.k1_cache import KE, PUTARAN, RENCANA, SPLIT_DIR  # noqa: E402
from scripts.k1_lipatan import kelompok as kelompok_nomor  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

B = 4000
LENGAN = list(RENCANA)
LENGAN = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]
UKUR = os.environ.get("K1_UKUR", "ukur.npz")          # mis. ukur-kordon.npz (acuan Kordon)
U = dict(np.load(KE / UKUR))
if PUTARAN == "k1":
    kelompok = kelompok_nomor
else:                                                  # klaster = komponen audit (amandemen K1u)
    import yaml
    _KOM = yaml.safe_load((SPLIT_DIR / "kelompok.yaml").read_text())

    def kelompok(n):
        return _KOM[n]


def g(l, s, f, bag, k):
    return U["%s|%d|%d|%s|%s" % (l, s, f, bag, k)]


# ---- bobot bootstrap per pasien, di dalam lipatan uji
rng = np.random.default_rng(20261201)
W = {}                                     # pasien -> (B,)
NAMA = {f: [str(x) for x in g("dasar", 0, f, "uji", "nama")] for f in range(5)}
for f in range(5):
    gr = sorted({kelompok(n) for n in NAMA[f]})
    c = rng.multinomial(len(gr), np.ones(len(gr)) / len(gr), size=B)
    for j, p in enumerate(gr):
        W[p] = c[:, j].astype(np.float32)
NP = len(W)


def bobot(f, bag):
    nm = [str(x) for x in g("dasar", 0, f, bag, "nama")]
    return np.stack([W[kelompok(n)] for n in nm], 1)     # (B,n)


WB = {(f, bag): bobot(f, bag) for f in range(5) for bag in ("uji", "kalibrasi")}
NU = np.array([len(NAMA[f]) for f in range(5)])


def rw(x, w):
    o = np.argsort(x, kind="stable"); ws = w[:, o]
    cs = np.cumsum(ws, 1) - ws / 2
    r = np.empty_like(cs); r[:, o] = cs
    return r


def rho_boot(x, y, w):
    rx, ry = rw(x, w), rw(y, w); n = w.sum(1, keepdims=True)
    rx = rx - (w * rx).sum(1, keepdims=True) / n; ry = ry - (w * ry).sum(1, keepdims=True) / n
    return (w * rx * ry).sum(1) / np.sqrt((w * rx * rx).sum(1) * (w * ry * ry).sum(1))


def rho1(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def stat(l, kx, ky, tanda=1):
    """rho dalam lipatan, berbobot n, rerata seed -> (T, boot(B), per_seed)."""
    ps, bt = [], []
    for s in RENCANA[l]:
        r = [rho1(g(l, s, f, "uji", kx), g(l, s, f, "uji", ky)) for f in range(5)]
        ps.append(float(np.average(r, weights=NU)))
        bt.append(np.average([rho_boot(g(l, s, f, "uji", kx), g(l, s, f, "uji", ky), WB[f, "uji"])
                              for f in range(5)], axis=0, weights=NU))
    return float(np.mean(ps)), np.mean(bt, 0), ps


def bench(l, k, R=20):
    r0 = np.random.default_rng(11); ps, bt = [], []
    for s in RENCANA[l]:
        for _ in range(R):
            a, b_ = [], []
            for f in range(5):
                sd = g(l, s, f, "uji", k); z = np.abs(r0.standard_normal(len(sd))) * sd
                a.append(rho1(sd, z)); b_.append(rho_boot(sd, z, WB[f, "uji"]))
            ps.append(np.average(a, weights=NU)); bt.append(np.average(b_, axis=0, weights=NU))
    # rerata simulasi sebagai titik; boot = rerata atas tarikan (ragam sampling saja)
    return float(np.mean(ps)), np.mean(bt, 0), [float(x) for x in np.percentile(ps, [2.5, 97.5])]


def qb(score, w, alpha):
    o = np.argsort(score); cw = np.cumsum(w[:, o], 1); n = w.sum(1)
    k = np.ceil((n + 1) * (1 - alpha)); idx = (cw >= k[:, None]).argmax(1)
    q = score[o][idx]; return np.where(k > n, score.max(), q)


SKOR = {"konstan": lambda l, s, f, b: np.ones_like(g(l, s, f, b, "err")),
        "ternormalisasi": lambda l, s, f, b: g(l, s, f, b, "sd"),
        "pasangan_tetap": lambda l, s, f, b: g(l, s, f, b, "tetap"),
        "deviasi": lambda l, s, f, b: g(l, s, f, b, "dev"),
        "keparahan": lambda l, s, f, b: g(l, s, f, b, "yh") + 10.0}
AC = np.concatenate([g("dasar", 0, f, "uji", "ac") for f in range(5)])
T3 = np.quantile(AC, [1 / 3, 2 / 3])


def konformal(l, alpha):
    """per skor: cakupan, lebar (T, boot) keseluruhan dan per tertil."""
    out = {}
    for nm, fn in SKOR.items():
        acc = {}
        for s in RENCANA[l]:
            for f in range(5):
                uk, uu = fn(l, s, f, "kalibrasi"), fn(l, s, f, "uji")
                sc = g(l, s, f, "kalibrasi", "err") / uk
                n = len(sc); k = int(np.ceil((n + 1) * (1 - alpha)))
                q0 = np.sort(sc)[k - 1]; qB = qb(sc, WB[f, "kalibrasi"], alpha)
                eu, ac, w = g(l, s, f, "uji", "err"), g(l, s, f, "uji", "ac"), WB[f, "uji"]
                for tn, m in (("semua", np.ones(len(ac), bool)), ("ringan", ac <= T3[0]),
                              ("sedang", (ac > T3[0]) & (ac <= T3[1])), ("berat", ac > T3[1])):
                    d = acc.setdefault(tn, [0, 0, 0, 0, 0, 0])
                    d[0] += (eu[m] <= q0 * uu[m]).sum(); d[1] += (2 * q0 * uu[m]).sum(); d[2] += m.sum()
                    th = eu[m][None] <= qB[:, None] * uu[m][None]
                    d[3] = d[3] + (w[:, m] * th).sum(1); d[4] = d[4] + (w[:, m] * 2 * qB[:, None] * uu[m][None]).sum(1)
                    d[5] = d[5] + w[:, m].sum(1)
        out[nm] = {tn: ((d[0] / d[2], d[3] / d[5]), (d[1] / d[2], d[4] / d[5])) for tn, d in acc.items()}
    return out


def ci(b, lv=95):
    return [round(float(x), 4) for x in np.nanpercentile(b, [(100 - lv) / 2, 100 - (100 - lv) / 2])]


def main():
    hip, K = {h: {} for h in ("H1", "H2", "H3", "H4", "H5")}, {}
    has = {"B": B, "n_pasien": NP, "n_citra": int(NU.sum()), "lengan": {}}
    konf = {(l, a): konformal(l, a) for l in LENGAN for a in (0.1, 0.05)}
    for l in LENGAN:
        so = stat(l, "sd", "err"); be = bench(l, "sd"); tt = stat(l, "tetap", "err_t")
        sv = stat(l, "sd", "ac"); yh = stat(l, "yh", "err")
        c = konf[l, 0.1]; d4 = (c["ternormalisasi"]["semua"][1][0] - c["konstan"]["semua"][1][0],
                                c["ternormalisasi"]["semua"][1][1] - c["konstan"]["semua"][1][1])
        hip["H1"][l] = (be[0] - so[0], be[1] - so[1]); hip["H2"][l] = (tt[0] - so[0], tt[1] - so[1])
        hip["H3"][l] = (-sv[0], -sv[1]); hip["H4"][l] = d4; hip["H5"][l] = (yh[0], yh[1])
        L = has["lengan"][l] = {"utama": {
            "rho_sd_err": [so[0], ci(so[1])], "per_seed": so[2], "benchmark": [be[0], be[2]],
            "rho_tetap_err_t": [tt[0], ci(tt[1])], "benchmark_tetap": [(b2 := bench(l, "tetap"))[0], b2[2]],
            "rho_sd_keparahan": [sv[0], ci(sv[1])], "rho_yhat_err": [yh[0], ci(yh[1])]}}
        # gabungan lintas lipatan (sensitivitas)
        L["utama"]["rho_gabungan"] = round(float(np.mean([rho1(
            np.concatenate([g(l, s, f, "uji", "sd") for f in range(5)]),
            np.concatenate([g(l, s, f, "uji", "err") for f in range(5)])) for s in RENCANA[l]])), 4)
        L["sekunder"] = {}
        for nm, x, y in (("dev~err", "dev", "err"), ("tetap~err", "tetap", "err"), ("sd04~err", "sd04", "err"),
                         ("konstan~err", "sdkons", "err"), ("konstan~keparahan", "sdkons", "ac"),
                         ("oracle~err", "sdor", "err"), ("oracle_tetap~err_t", "tetapor", "err_t"),
                         ("K3z_sd~err", "sdz", "err"), ("K3z_dev~err", "devz", "err"), ("K3z_tetap~err_t", "tetapz", "err_t"),
                         ("K3r_sd~err", "sdr", "err"), ("K3r_dev~err", "devr", "err"), ("K3r_sd~keparahan", "sdr", "ac"),
                         ("K3z_sd~keparahan", "sdz", "ac"), ("tetap~keparahan", "tetap", "ac"), ("tetapr~err_t", "tetapr", "err_t"),
                         ("ganti~keparahan", "ganti", "ac"), ("err~keparahan", "err", "ac"), ("sd~yhat", "sd", "yh")):
            t = stat(l, x, y); L["sekunder"][nm] = [round(t[0], 4), ci(t[1])]
        # deskriptif
        C = lambda k: np.stack([np.concatenate([g(l, s, f, "uji", k) for f in range(5)]) for s in RENCANA[l]])  # noqa: E731
        ac, yv = C("ac"), C("yh"); se = yv - ac
        L["deskriptif"] = {
            "MAE_utama": round(float(C("err").mean()), 3), "bias_utama": round(float(se.mean()), 3),
            "galat_bertanda_tertil": [round(float(se[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "inflasi_tertil": [round(float(C("infl")[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "sd_tertil": [round(float(C("sd")[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "tetap_tertil": [round(float(C("tetap")[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "sdr_tertil": [round(float(C("sdr")[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "err_tertil": [round(float(C("err")[:, m].mean()), 2) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "ganti_tertil": [round(float(C("ganti")[:, m].mean()), 3) for m in (AC <= T3[0], (AC > T3[0]) & (AC <= T3[1]), AC > T3[1])],
            "beda_PR": round(float(C("beda").mean()), 3), "pil_rerata": round(float(C("pil").mean()), 3),
            "var_kem": round(float(C("kem").var(1).mean()), 2), "var_pil": round(float(C("pil").var(1).mean()), 2),
            "kov_kem_pil": round(float(np.mean([np.cov(a, b)[0, 1] for a, b in zip(C("kem"), C("pil"))])), 2)}
        L["konformal"] = {}
        for a in (0.1, 0.05):
            L["konformal"][str(a)] = {nm: {tn: {"cakupan": [round(float(v[0][0]), 4), ci(v[0][1])],
                                              "lebar": [round(float(v[1][0]), 3), ci(v[1][1])]} for tn, v in x.items()}
                                      for nm, x in konf[l, a].items()}
            k0 = konf[l, a]["konstan"]["semua"][1]
            for nm in SKOR:
                if nm != "konstan":
                    x = konf[l, a][nm]["semua"][1]; d = x[1] - k0[1]
                    L["konformal"][str(a)][nm]["selisih_lebar"] = {"T": round(float(x[0] - k0[0]), 4), "ci95": ci(d), "ci90": ci(d, 90)}
        e90 = L["konformal"]["0.1"]["keparahan"]["selisih_lebar"]["ci90"]
        L["ekuivalensi_5deg"] = bool(e90[0] > -5 and e90[1] < 5)
    # inferensi primer
    pv = []
    has["primer"] = {}
    for h, per in hip.items():
        T = np.array([per[l][0] for l in LENGAN]); Bm = np.stack([per[l][1] for l in LENGAN], 1)
        # pemusatan pada rerata bootstrap: rho berbobot dan titik memiliki bias kecil bersama
        SE = Bm.std(0, ddof=1); c = np.percentile(np.abs((Bm - Bm.mean(0)) / SE).max(1), 95)
        has["primer"][h] = {l: {"T": round(float(T[i]), 4), "simultan95": [round(float(T[i] - c * SE[i]), 4), round(float(T[i] + c * SE[i]), 4)]}
                            for i, l in enumerate(LENGAN)}
        has["primer"][h]["c"] = round(float(c), 3)
        for i, l in enumerate(LENGAN):
            p = (1 + ((Bm[:, i] - Bm[:, i].mean()) >= T[i]).sum()) / (B + 1)
            has["primer"][h][l]["p"] = float(p); pv.append((p, h, l))
    pv.sort(); m, run = len(pv), 0.0
    for j, (p, h, l) in enumerate(pv):
        run = max(run, min(1.0, p * (m - j))); has["primer"][h][l]["p_holm25"] = round(run, 5)
    keluar = {"k1": "k1-konfirmatori", "k1u": "k1u-utama"}[PUTARAN] + os.environ.get("K1_AKHIRAN", "") + ".json"
    (AKAR / "results" / keluar).write_text(json.dumps(has, indent=1, ensure_ascii=False) + "\n")
    for h in has["primer"]:
        for l in LENGAN:
            v = has["primer"][h][l]; print(h, l, v["T"], v["simultan95"], "p_holm", v["p_holm25"])


if __name__ == "__main__":
    main()
