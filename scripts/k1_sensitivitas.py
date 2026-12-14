"""K1 -- sensitivitas PASCA-HOC untuk revisi 2 (tidak mengubah hasil primer).

    conda run -n skoliosis python scripts/k1_sensitivitas.py
Butuh results/e1-cache/k1/ukur.npz dan results/k1-duplikat.json (k1_duplikat.py).
Keluaran results/k1-sensitivitas.json dan results/k1-per-lipatan.csv (tanpa data per citra).

1. benchmark    R = 500 tarikan per seed, galat Monte Carlo, H1 diulang; CI simultan rho_off; P mentah.
2. varian       25 uji diulang pada pengelompokan/penyaringan lain. 'bersih' mengeluarkan citra uji
                (dan kalibrasi) yang kelompok gabungannya ada di data latih lipatan itu.
3. lantai/klip  skor berlantai dan interval dipotong ke [0,90].
4. ekuivalensi  CI 90% selisih lebar terhadap margin 2,5/5/10 derajat.
5. per lipatan  taksiran dan P mentah tiap konfigurasi-seed-lipatan.
"""
from __future__ import annotations
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import scripts.k1_analisis as A  # noqa: E402
from scripts.k1_cache import HASIL, PUTARAN, RENCANA  # noqa: E402
from scripts.k1_lipatan import kelompok  # noqa: E402

LG, B = A.LENGAN, A.B
U0 = A.U
HIP = ("H1", "H2", "H3", "H4", "H5")
SPLIT = [yaml.safe_load((AKAR / "configs/split-k1" / ("split-k%d.yaml" % f)).read_text()) for f in range(5)]
SEMUA = sorted({n for s in SPLIT for b in s.values() for n in b})
DUP = json.loads((AKAR / "results" / "k1-duplikat.json").read_text())["antar_kelompok"]
TERBESAR = "n254"


# ---------- pengelompokan
def tunggal(n):
    k = kelompok(n)
    return n if k == "coronal" else k


def tanggal(n):
    k = kelompok(n)
    return n if k == "coronal" else k + re.search(r"1th-(\d\d-\w+-\d{4})", n)[1]


def gabung(ambang):
    """Kelompok nomor (tanpa nomor = tunggal), disatukan bila ada pasang >= ambang inlier."""
    par = {}

    def cari(x):
        par.setdefault(x, x)
        while par[x] != x:
            x = par[x]
        return x
    for a, b, k in DUP:
        if k >= ambang:
            x, y = cari(tunggal(a)), cari(tunggal(b))
            par[max(x, y)] = min(x, y)
    return {n: cari(tunggal(n)) for n in SEMUA}


def varian():
    g0 = {n: kelompok(n) for n in SEMUA}
    v = {"asli": (g0, None), "tanpa_nomor_dibuang": (g0, lambda n, f, bag: kelompok(n) == "coronal"),
         "tanpa_nomor_tunggal": ({n: tunggal(n) for n in SEMUA}, None),
         "nomor_tanggal": ({n: tanggal(n) for n in SEMUA}, None),
         "tanpa_kelompok_terbesar": (g0, lambda n, f, bag: kelompok(n) == TERBESAR)}
    for nm, t in (("bersih_radiograf", 100), ("bersih_pasien20", 20), ("bersih_pasien12", 12)):
        G = gabung(t)
        latih = [{G[n] for n in s["latih"]} for s in SPLIT]
        uji = [{G[n] for n in s["uji"]} for s in SPLIT]
        v[nm] = (G, lambda n, f, bag, G=G, latih=latih, uji=uji: G[n] in latih[f] or (bag == "kalibrasi" and G[n] in uji[f]))
    v["gabung_tanpa_buang"] = (gabung(20), None)
    return v


def pasang(G, buang):
    """Bangun ulang global k1_analisis untuk varian ini."""
    A.U = {}
    for k, x in U0.items():
        l, s, f, bag, _ = k.split("|")
        if buang is not None:
            nm = U0["|".join((l, s, f, bag, "nama"))]
            x = x[np.array([not buang(str(n), int(f), bag) for n in nm])]
        A.U[k] = x
    A.NAMA = {f: [str(x) for x in A.g("dasar", 0, f, "uji", "nama")] for f in range(5)}
    rng = np.random.default_rng(20261201)
    # kelompok dapat melintasi lipatan (varian gabung): strata = lipatan pertama, satu bobot untuk semua perannya
    asal = {}
    for f in range(5):
        for bag in ("uji", "kalibrasi"):
            for n in (str(x) for x in A.g("dasar", 0, f, bag, "nama")):
                asal.setdefault(G[n], f if bag == "uji" else (f + 1) % 5)
    A.W = {}
    for f in range(5):
        gr = sorted(p for p, h in asal.items() if h == f)
        c = rng.multinomial(len(gr), np.ones(len(gr)) / len(gr), size=B)
        for j, p in enumerate(gr):
            A.W[p] = c[:, j].astype(np.float32)
    A.WB = {(f, bag): np.stack([A.W[G[str(n)]] for n in A.g("dasar", 0, f, bag, "nama")], 1)
            for f in range(5) for bag in ("uji", "kalibrasi")}
    A.NU = np.array([len(A.NAMA[f]) for f in range(5)])
    A.AC = np.concatenate([A.g("dasar", 0, f, "uji", "ac") for f in range(5)])


# ---------- inferensi
def bench(l, k, R, benih=11, per=False):
    """Seperti A.bench, dengan peringkat sd dihitung sekali. -> (T, boot, galat MC, rentang)."""
    r0 = np.random.default_rng(benih); ps, bt, lip = [], 0.0, {}
    for s in RENCANA[l]:
        for f in range(5):
            sd, w = A.g(l, s, f, "uji", k), A.WB[f, "uji"]
            rx = A.rw(sd, w); n = w.sum(1, keepdims=True); rx = rx - (w * rx).sum(1, keepdims=True) / n
            sx = (w * rx * rx).sum(1); rd = A.rankdata(sd); a, b = [], 0.0
            for _ in range(R):
                z = np.abs(r0.standard_normal(len(sd))) * sd
                a.append(np.corrcoef(rd, A.rankdata(z))[0, 1])
                ry = A.rw(z, w); ry = ry - (w * ry).sum(1, keepdims=True) / n
                b = b + (w * rx * ry).sum(1) / np.sqrt(sx * (w * ry * ry).sum(1))
            lip[s, f] = (np.array(a), b / R)
        ps.append(np.average([lip[s, f][0] for f in range(5)], axis=0, weights=A.NU))
        bt = bt + np.average([lip[s, f][1] for f in range(5)], axis=0, weights=A.NU)
    ps = np.array(ps)
    o = (float(ps.mean()), bt / len(RENCANA[l]), float(ps.std(ddof=1) / np.sqrt(ps.size)), [float(x) for x in np.percentile(ps, [2.5, 97.5])])
    return o + (lip,) if per else o


def inferensi(hip):
    out, pv = {}, []
    for h, per in hip.items():
        T = np.array([per[l][0] for l in LG]); Bm = np.stack([per[l][1] for l in LG], 1)
        SE = Bm.std(0, ddof=1); c = np.percentile(np.abs((Bm - Bm.mean(0)) / SE).max(1), 95)
        out[h] = {}
        for i, l in enumerate(LG):
            p = (1 + ((Bm[:, i] - Bm[:, i].mean()) >= T[i]).sum()) / (B + 1)
            out[h][l] = {"T": round(float(T[i]), 4), "simultan95": [round(float(T[i] - c * SE[i]), 4), round(float(T[i] + c * SE[i]), 4)], "p": float(p)}
            pv.append((p, h, l))
    pv.sort(); m, run = len(pv), 0.0
    for j, (p, h, l) in enumerate(pv):
        run = max(run, min(1.0, p * (m - j))); out[h][l]["p_holm25"] = round(run, 5)
    return out


def lolos(o):
    return {h: int(sum(o[h][l]["p_holm25"] <= .05 for l in LG)) for h in HIP}


def primer(R):
    hip, so_, inf = {h: {} for h in HIP}, {}, {}
    for l in LG:
        so = A.stat(l, "sd", "err"); tt = A.stat(l, "tetap", "err_t"); sv = A.stat(l, "sd", "ac"); yh = A.stat(l, "yh", "err")
        be = bench(l, "sd", R); c = A.konformal(l, 0.1)
        a, b = c["ternormalisasi"]["semua"][1], c["konstan"]["semua"][1]
        hip["H1"][l] = (be[0] - so[0], be[1] - so[1]); hip["H2"][l] = (tt[0] - so[0], tt[1] - so[1])
        hip["H3"][l] = (-sv[0], -sv[1]); hip["H4"][l] = (a[0] - b[0], a[1] - b[1]); hip["H5"][l] = (yh[0], yh[1])
        so_[l] = so
        mae = np.mean([np.concatenate([A.g(l, s, f, "uji", "err") for f in range(5)]).mean() for s in RENCANA[l]])
        kep = c["keparahan"]["semua"][1]; d = kep[1] - b[1]
        inf[l] = {"benchmark": round(be[0], 4), "galat_mc": round(be[2], 4), "rentang_tarikan": [round(x, 4) for x in be[3]],
                  "rho_off": round(so[0], 4), "MAE": round(float(mae), 3),
                  "cakupan90": {k: round(float(c[k]["semua"][0][0]), 4) for k in c},
                  "keparahan-konstan": [round(float(kep[0] - b[0]), 2), [round(x, 2) for x in A.ci(d, 90)]]}
    o = inferensi(hip)
    # CI simultan rho_off sendiri
    T = np.array([so_[l][0] for l in LG]); Bm = np.stack([so_[l][1] for l in LG], 1); SE = Bm.std(0, ddof=1)
    cc = np.percentile(np.abs((Bm - Bm.mean(0)) / SE).max(1), 95)
    for i, l in enumerate(LG):
        inf[l]["rho_off_simultan95"] = [round(float(T[i] - cc * SE[i]), 4), round(float(T[i] + cc * SE[i]), 4)]
        inf[l]["rho_off_ci95"] = A.ci(Bm[:, i])
    return {"uji": o, "lolos": lolos(o), "rincian": inf, "n_uji": int(A.NU.sum()), "n_per_lipatan": [int(x) for x in A.NU],
            "n_kalibrasi": [len(A.g("dasar", 0, f, "kalibrasi", "err")) for f in range(5)],
            "n_kelompok_uji": None}


def jalan_varian(a):
    nm, R = a
    G, buang = varian()[nm]; pasang(G, buang)
    r = primer(R); r["n_kelompok_uji"] = len({G[n] for f in range(5) for n in A.NAMA[f]}); r["R"] = R
    if nm in ("asli", "bersih_pasien20"):
        z = {}
        for l in LG:
            so = A.stat(l, "sd", "err"); dn = A.stat(l, "sdz", "err"); c = A.konformal(l, 0.1)
            se = np.mean([np.concatenate([A.g(l, s, f, "uji", "yh") - A.g(l, s, f, "uji", "ac") for f in range(5)]) for s in RENCANA[l]], 0)
            z[l] = {"donor": [round(dn[0], 3), A.ci(dn[1])], "donor-bebas": [round(dn[0] - so[0], 3), A.ci(dn[1] - so[1])],
                    "bias_berat": round(float(se[A.AC > A.T3[1]].mean()), 2), "bias_ringan": round(float(se[A.AC <= A.T3[0]].mean()), 2),
                    "cakupan90_berat": {k: round(float(c[k]["berat"][0][0]), 3) for k in c}, "cakupan90_ringan": {k: round(float(c[k]["ringan"][0][0]), 3) for k in c}}
        r["sekunder"] = z
        if buang is not None:          # donor: buang pula citra uji yang bertaut dengan citra kalibrasi (sumber donor)
            kal = [{G[n] for n in s["kalibrasi"]} for s in SPLIT]
            pasang(G, lambda n, f, bag: buang(n, f, bag) or (bag == "uji" and G[n] in kal[f]))
            r["donor_tanpa_taut_kalibrasi"] = {"n_uji": int(A.NU.sum()), **{l: round(A.stat(l, "sdz", "err")[0] - A.stat(l, "sd", "err")[0], 3) for l in LG}}
    return nm, r


# ---------- lantai dan klip
def qb_lantai(u, w, p):
    o = np.argsort(u); cw = np.cumsum(w[:, o], 1)
    return u[o][(cw >= p * w.sum(1, keepdims=True)).argmax(1)]


def konf_lantai(l, alpha):
    """skor sd/dev dengan lantai: tanpa, 2,5 derajat, persentil ke-10 kalibrasi; lebar tanpa dan dengan klip [0,90]."""
    out = {}
    for nm in ("konstan", "ternormalisasi", "pasangan_tetap", "deviasi", "keparahan"):
        for lt in ("tanpa", "2.5", "p10") if nm in ("ternormalisasi", "pasangan_tetap", "deviasi") else ("tanpa",):
            d = np.zeros(4); D = [np.zeros(B) for _ in range(4)]
            for s in RENCANA[l]:
                for f in range(5):
                    uk, uu = A.SKOR[nm](l, s, f, "kalibrasi"), A.SKOR[nm](l, s, f, "uji")
                    ek, eu, yh = A.g(l, s, f, "kalibrasi", "err"), A.g(l, s, f, "uji", "err"), A.g(l, s, f, "uji", "yh")
                    wk, wu = A.WB[f, "kalibrasi"], A.WB[f, "uji"]
                    if lt == "p10":
                        n1 = len(uk); t0 = np.sort(uk)[int(np.ceil(.1 * n1)) - 1]; tB = qb_lantai(uk, wk, .1)
                    else:
                        t0 = float(lt) if lt != "tanpa" else 0.0; tB = np.full(B, t0)
                    n = len(uk); k = int(np.ceil((n + 1) * (1 - alpha))); m0 = np.maximum(uu, t0)
                    q0 = np.sort(ek / np.maximum(uk, t0))[k - 1]
                    sc = ek[None] / np.maximum(uk[None], tB[:, None]); o = np.argsort(sc, 1)
                    cw = np.cumsum(np.take_along_axis(wk, o, 1), 1); nn = wk.sum(1); kk = np.ceil((nn + 1) * (1 - alpha))
                    ss = np.take_along_axis(sc, o, 1); qB = np.take_along_axis(ss, (cw >= kk[:, None]).argmax(1)[:, None], 1)[:, 0]
                    qB = np.where(kk > nn, sc.max(1), qB)
                    h0 = q0 * m0; hB = qB[:, None] * np.maximum(uu[None], tB[:, None])
                    kl = lambda h: np.minimum(yh + h, 90.0) - np.maximum(yh - h, 0.0)  # noqa: E731
                    for j, (x0, xB) in enumerate(((eu <= h0, eu[None] <= hB), (2 * h0, 2 * hB), (kl(h0), kl(hB)))):
                        d[j] += x0.sum(); D[j] += (wu * xB).sum(1)
                    d[3] += len(uu); D[3] += wu.sum(1)
            out[nm + "|" + lt] = {"cakupan": [round(float(d[0] / d[3]), 4), A.ci(D[0] / D[3])],
                                  "lebar": [round(float(d[1] / d[3]), 2), [round(x, 2) for x in A.ci(D[1] / D[3])]],
                                  "lebar_klip": [round(float(d[2] / d[3]), 2), [round(x, 2) for x in A.ci(D[2] / D[3])]],
                                  "_b": (d[2] / d[3], D[2] / D[3], d[1] / d[3], D[1] / D[3])}
    kon = out["konstan|tanpa"]["_b"]
    for k, v in out.items():
        b = v.pop("_b")
        if k != "konstan|tanpa":
            v["klip-konstan"] = [round(float(b[0] - kon[0]), 2), [round(x, 2) for x in A.ci(b[1] - kon[1])]]
            v["lebar-konstan"] = [round(float(b[2] - kon[2]), 2), [round(x, 2) for x in A.ci(b[3] - kon[3])]]
            v["klip-konstan_ci90"] = [round(x, 2) for x in A.ci(b[1] - kon[1], 90)]
    out["konstan|tanpa"].pop("_b", None)
    return out


def jalan_lantai(a):
    l, al, bersih = a
    if bersih:
        pasang(*varian()["bersih_pasien12"])
    else:
        pasang(*varian()["asli"])
    return l, al, bersih, konf_lantai(l, al)


# ---------- per lipatan
def per_lipatan(R=200):
    if PUTARAN == "k1":
        pasang(*varian()["asli"])
    baris = []
    p1 = lambda T, b: (1 + ((b - b.mean()) >= T).sum()) / (B + 1)  # noqa: E731
    for l in LG:
        lip = bench(l, "sd", R, per=True)[4]
        for s in RENCANA[l]:
            kum = {}
            for f in range(5):
                w = A.WB[f, "uji"]; g = lambda k: A.g(l, s, f, "uji", k)  # noqa: E731
                r = {k: (A.rho1(g(x), g(y)), A.rho_boot(g(x), g(y), w)) for k, (x, y) in
                     {"off": ("sd", "err"), "fix": ("tetap", "err_t"), "sev": ("sd", "ac"), "yh": ("yh", "err")}.items()}
                be = (float(lip[s, f][0].mean()), lip[s, f][1])
                H = {"H1": (be[0] - r["off"][0], be[1] - r["off"][1]), "H2": (r["fix"][0] - r["off"][0], r["fix"][1] - r["off"][1]),
                     "H3": (-r["sev"][0], -r["sev"][1]), "H5": r["yh"]}
                b = {"konfigurasi": l, "seed": s, "lipatan": f, "n_uji": len(g("err")), "n_kelompok": len({A.kelompok(str(n)) for n in g("nama")}),
                     "MAE": g("err").mean(), "rho_off": r["off"][0], "benchmark": be[0], "rho_fix": r["fix"][0],
                     "rho_sebaran_keparahan": r["sev"][0], "rho_yhat": r["yh"][0]}
                for h, (T, bt) in H.items():
                    b["p_" + h] = p1(T, bt); kum.setdefault(h, []).append((T, bt))
                for al, tk in ((.1, "90"), (.05, "95")):
                    for nm, fn in A.SKOR.items():
                        uk, uu = fn(l, s, f, "kalibrasi"), fn(l, s, f, "uji")
                        sc = np.sort(A.g(l, s, f, "kalibrasi", "err") / uk); q = sc[int(np.ceil((len(sc) + 1) * (1 - al))) - 1]
                        b["cakupan%s_%s" % (tk, nm)] = (g("err") <= q * uu).mean(); b["lebar%s_%s" % (tk, nm)] = (2 * q * uu).mean()
                baris.append(b)
            a = [x for x in baris if x["konfigurasi"] == l and x["seed"] == s and x["lipatan"] != "semua"]
            t = {k: float(np.average([x[k] for x in a], weights=A.NU)) for k in a[0] if k not in ("konfigurasi", "seed", "lipatan", "n_uji", "n_kelompok") and not k.startswith("p_")}
            t.update(konfigurasi=l, seed=s, lipatan="semua", n_uji=int(A.NU.sum()), n_kelompok=sum(x["n_kelompok"] for x in a))
            for h, v in kum.items():
                t["p_" + h] = p1(np.average([x[0] for x in v], weights=A.NU), np.average([x[1] for x in v], axis=0, weights=A.NU))
            baris.append(t)
    HASIL.mkdir(parents=True, exist_ok=True)
    with open(HASIL / "k1-per-lipatan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(baris[0]), lineterminator="\n"); w.writeheader()
        for x in baris:
            w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in x.items()})
    ring = {}
    for l in LG:
        a = [x for x in baris if x["konfigurasi"] == l and x["lipatan"] != "semua"]; z = [x for x in baris if x["konfigurasi"] == l and x["lipatan"] == "semua"]
        ring[l] = {"rho_off_lipatan": [round(min(x["rho_off"] for x in a), 3), round(max(x["rho_off"] for x in a), 3)],
                   "rho_off_seed": [round(min(x["rho_off"] for x in z), 3), round(max(x["rho_off"] for x in z), 3)],
                   "H1_T_positif": "%d/%d" % (sum(x["benchmark"] > x["rho_off"] for x in a), len(a)),
                   "H2_T_positif": "%d/%d" % (sum(x["rho_fix"] > x["rho_off"] for x in a), len(a)),
                   "H3_T_positif": "%d/%d" % (sum(x["rho_sebaran_keparahan"] < 0 for x in a), len(a)),
                   "H4_T_positif": "%d/%d" % (sum(x["lebar90_ternormalisasi"] > x["lebar90_konstan"] for x in a), len(a)),
                   "H5_T_positif": "%d/%d" % (sum(x["rho_yhat"] > 0 for x in a), len(a)),
                   "MAE_lipatan": [round(min(x["MAE"] for x in a), 2), round(max(x["MAE"] for x in a), 2)],
                   "sd_antar_seed_rho_off": round(float(np.std([x["rho_off"] for x in z], ddof=1)), 3) if len(z) > 1 else None}
    return ring


def audit():
    """Kebocoran lipatan K1 dan split lama di bawah kelompok gabungan; selisih label pada radiograf yang sama."""
    from src.data.dataset import DIR_TXT
    nama = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
    sd = dict(zip(nama, np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")[:, 0]))
    out = {"pasang_radiograf_sama": sum(k >= 100 for *_, k in DUP), "pasang_ge20": sum(k >= 20 for *_, k in DUP), "pasang_ge12": sum(k >= 12 for *_, k in DUP)}
    d = np.array([abs(sd[a] - sd[b]) for a, b, k in DUP if k >= 100])
    out["selisih_label_radiograf_sama"] = {"n": len(d), "median": round(float(np.median(d)), 2), "rerata": round(float(d.mean()), 2), "maks": round(float(d.max()), 2), "jumlah_gt5": int((d > 5).sum())}
    mitra = {}
    for a, b, k in DUP:
        if k >= 100:
            mitra.setdefault(a, set()).add(b); mitra.setdefault(b, set()).add(a)
    out["uji_dgn_radiograf_sama_di_latih"] = sum(bool(mitra.get(n, set()) & set(s["latih"])) for s in SPLIT for n in s["uji"])
    lama = yaml.safe_load((AKAR / "configs" / "split.yaml").read_text())
    kunci = {k: v for k, v in lama.items() if isinstance(v, list)}
    for t in (100, 20, 12):
        G = gabung(t); GS = lambda n: G.get(n, tunggal(n))  # noqa: E731
        r = {"kelompok": len(set(G.values())),
             "uji_bocor": [sum(G[n] in {G[m] for m in s["latih"]} for n in s["uji"]) for s in SPLIT],
             "kal_bocor": [sum(G[n] in {G[m] for m in s["latih"]} or G[n] in {G[m] for m in s["uji"]} for n in s["kalibrasi"]) for s in SPLIT]}
        r["uji_bocor_total"] = sum(r["uji_bocor"]); r["kal_bocor_total"] = sum(r["kal_bocor"])
        if {"latih", "kalibrasi", "uji"} <= set(kunci):
            la = {GS(m) for m in kunci["latih"]}
            r["split_lama_bocor"] = {b: "%d/%d" % (sum(GS(n) in la for n in kunci[b]), len(kunci[b])) for b in ("kalibrasi", "uji")}
        out["ambang%d" % t] = r
    return out


def label_geometri():
    """Selisih label utama dan maksimum 136 pasangan pada landmark acuan (pers. 6)."""
    from scripts.k1_ukur import sp
    from scripts.x_bersama import acuan_asli, vektor_kemiringan
    from src.data.dataset import DIR_TXT
    nama = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
    a = np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")
    d = np.abs(np.array([sp(vektor_kemiringan(acuan_asli(n))).max() for n in nama]) - a[:, 0]); m = a.max(1) <= 90
    return {"n": int(m.sum()), "median": round(float(np.median(d[m])), 4), "maks": round(float(d[m].max()), 4), "dikeluarkan": [round(float(x), 1) for x in sorted(d[~m])]}


def ringkas_asli(R):
    """varian asli tanpa pasang ulang (k1u: klaster komponen audit sudah terpasang di k1_analisis)."""
    r = primer(R); r["n_kelompok_uji"] = len({A.kelompok(n) for f in range(5) for n in A.NAMA[f]}); r["R"] = R
    z = {}
    for l in LG:
        so = A.stat(l, "sd", "err"); dn = A.stat(l, "sdz", "err"); c = A.konformal(l, 0.1)
        se = np.mean([np.concatenate([A.g(l, s, f, "uji", "yh") - A.g(l, s, f, "uji", "ac") for f in range(5)]) for s in RENCANA[l]], 0)
        z[l] = {"donor": [round(dn[0], 3), A.ci(dn[1])], "donor-bebas": [round(dn[0] - so[0], 3), A.ci(dn[1] - so[1])],
                "bias_berat": round(float(se[A.AC > A.T3[1]].mean()), 2), "bias_ringan": round(float(se[A.AC <= A.T3[0]].mean()), 2),
                "cakupan90_berat": {k: round(float(c[k]["berat"][0][0]), 3) for k in c}, "cakupan90_ringan": {k: round(float(c[k]["ringan"][0][0]), 3) for k in c}}
    r["sekunder"] = z
    return r


def main_k1u():
    if A.UKUR != "ukur.npz":           # acuan lain (mis. Kordon): hanya baris ringkasan untuk tabel sensitivitas
        nm = A.UKUR.removeprefix("ukur-").removesuffix(".npz")
        r = ringkas_asli(100); HASIL.mkdir(parents=True, exist_ok=True)
        (HASIL / ("k1-sensitivitas-%s.json" % nm)).write_text(json.dumps({"varian": {"asli": r}}, indent=1, ensure_ascii=False) + "\n")
        print("k1u", nm, r["lolos"]); return
    has = {"per_lipatan": per_lipatan(), "varian": {"asli": ringkas_asli(500)}}
    has["lantai"] = {"asli": {str(al): {l: konf_lantai(l, al) for l in LG} for al in (.1, .05)}}
    K = json.loads((AKAR / "results" / "k1u-utama.json").read_text())
    has["ekuivalensi"] = {a: {l: {"T": (z := K["lengan"][l]["konformal"][a]["keparahan"]["selisih_lebar"])["T"], "ci90": z["ci90"],
                                  **{"dalam_%s" % m: bool(z["ci90"][0] > -m and z["ci90"][1] < m) for m in (2.5, 5, 10)}} for l in LG} for a in ("0.1", "0.05")}
    HASIL.mkdir(parents=True, exist_ok=True)
    (HASIL / "k1-sensitivitas.json").write_text(json.dumps(has, indent=1, ensure_ascii=False) + "\n")
    r = has["varian"]["asli"]; print("k1u", r["lolos"], "rho_off", [r["rincian"][l]["rho_off"] for l in LG])


def main():
    if PUTARAN != "k1":
        return main_k1u()
    has = {"label_geometri": label_geometri(), "audit_duplikat": audit()}
    print(json.dumps(has, indent=1))
    has["per_lipatan"] = per_lipatan()
    nm = list(varian())
    with Pool(8) as p:
        a1 = p.map_async(jalan_varian, [("asli", 500)] + [(x, 100) for x in nm if x != "asli"], chunksize=1)
        a2 = p.map_async(jalan_lantai, [(l, al, b) for l in LG for al in (.1, .05) for b in (False, True)], chunksize=1)
        has["varian"] = dict(a1.get()); lan = a2.get()
    has["lantai"] = {("bersih" if b else "asli"): {str(al): {l: r for l, x, y, r in lan if x == al and y == b} for al in (.1, .05)} for b in (False, True)}
    K = json.loads((AKAR / "results" / "k1-konfirmatori.json").read_text())
    has["ekuivalensi"] = {a: {l: {"T": (z := K["lengan"][l]["konformal"][a]["keparahan"]["selisih_lebar"])["T"], "ci90": z["ci90"],
                                  **{"dalam_%s" % m: bool(z["ci90"][0] > -m and z["ci90"][1] < m) for m in (2.5, 5, 10)}} for l in LG} for a in ("0.1", "0.05")}
    (AKAR / "results" / "k1-sensitivitas.json").write_text(json.dumps(has, indent=1, ensure_ascii=False) + "\n")
    for n, r in has["varian"].items():
        print(n, "n", r["n_uji"], "kel", r["n_kelompok_uji"], r["lolos"], "rho_off", [r["rincian"][l]["rho_off"] for l in LG])


if __name__ == "__main__":
    main()
