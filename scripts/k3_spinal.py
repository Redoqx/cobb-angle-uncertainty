"""K3 -- uji eksternal sintetis pada Spinal-AI2024 subset 5. Adendum K1u (ditetapkan sebelum dijalankan).

    K1_PUTARAN=k1u conda run -n skoliosis python scripts/k3_spinal.py prediksi   # GPU, sesudah pelatihan
    K1_PUTARAN=k1u conda run -n skoliosis python scripts/k3_spinal.py analisis
Spinal-AI2024 (Chen dkk., CurvNet, arXiv:2411.12604) berisi citra radiograf SINTETIS. Subset 5 adalah
set uji yang disarankan pembuatnya dan tidak pernah dipakai pada tahap mana pun studi ini.
- Sampel: 1000 citra subset 5, diambil acak dengan benih 20261206 (batas komputasi).
- Pra-pemrosesan: abu-abu, bingkai abu-abu seragam dipotong, lalu CLAHE dan letterbox seperti AASCE.
- Acuan: sudut utama = maksimum tiga sudut Cobb pada Cobb_spinal-AI2024-test_gt.txt.
- Setiap jaringan lipatan f memprediksi semua 1000 citra; interval conformal dikalibrasi pada citra
  KALIBRASI AASCE lipatan f (pergeseran distribusi: cakupan tidak dijamin).
- H1, H3, H4, H5 diuji seperti protokol (H2 butuh landmark acuan, tidak tersedia), bootstrap atas citra
  (citra sintetis dianggap saling bebas), B = 4000, Holm atas 20 uji.
Keluaran: <cache>/spinal-*.npz (tidak dilacak) dan results/<putaran>-spinal.json.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import src.runtime  # noqa: E402,F401
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scripts.k1_cache import KE, PUTARAN, RENCANA, anggota_ensemble  # noqa: E402

SP = AKAR / "data" / "spinal-ai2024" / "repo"
LG = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]
N, B = 1000, 4000


def sampel():
    gt = {}
    for baris in (SP / "Cobb_spinal-AI2024-test_gt.txt").read_text().split():
        n, *a = baris.split(","); gt[n] = max(float(x) for x in a)
    nama = sorted(gt)
    pilih = sorted(np.random.default_rng(20261206).choice(len(nama), N, replace=False))
    return [nama[i] for i in pilih], np.array([gt[nama[i]] for i in pilih])


def potong(g, tol=3, frak=0.98):
    pad = float(np.median(np.concatenate([g[:, 0], g[:, -1], g[0], g[-1]])))
    dekat = np.abs(g.astype(np.int16) - pad) <= tol
    kol = np.where(dekat.mean(0) < frak)[0]; bar = np.where(dekat.mean(1) < frak)[0]
    return g[bar[0]:bar[-1] + 1, kol[0]:kol[-1] + 1]


def prediksi():
    import torch
    from scripts.e1_cache_prediksi import muat_model, T4
    from scripts.eval_uncertainty import prediksi as pred
    from scripts.train_baseline import SKALA
    from src.data import transforms as T
    from src.geometry.cobb import cobb_angles
    nama, ac = sampel()
    citra, balik, tinggi = [], [], []
    for n in nama:
        g = potong(cv2.imread(str(SP / "Spinal-AI2024-subset5" / n), cv2.IMREAD_GRAYSCALE))
        h, w = g.shape; m = T.matriks_letterbox(w, h)
        citra.append((T.warp(T.clahe(g), m).astype(np.float32) / 255.0)[None]); balik.append(T.balik(m)); tinggi.append(float(h))
    citra = np.stack(citra); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for l in LG:
        for s in RENCANA[l]:
            for f in range(5):
                ke = KE / ("spinal-%s-seed%d-k%d.npz" % (l, s, f))
                if ke.exists():
                    continue
                b = ([T4 / ("%s-dasar-k%d-seed%d.pt" % (PUTARAN, f, x)) for x in anggota_ensemble(s)]
                     if l == "m-ensemble" else [T4 / ("%s-%s-k%d-seed%d.pt" % (PUTARAN, l, f, s))])
                sumber = {"m-dropout": "dropout", "m-ensemble": "ensemble"}.get(l, "hetero")
                torch.manual_seed(s); mod = muat_model(b, dev); MU, SG, YH = [], [], []
                with torch.no_grad():
                    for i in range(0, N, 8):
                        mu, sg = pred(mod, torch.from_numpy(citra[i:i + 8]).to(dev), sumber, 50)
                        MU += list(mu.cpu().numpy().astype(np.float64) * SKALA); SG += list(sg.cpu().numpy().astype(np.float64) * SKALA)
                for i in range(N):
                    YH.append(cobb_angles(T.terapkan_titik(balik[i], MU[i]), tinggi[i])["main"])
                np.savez_compressed(ke, mu=np.array(MU), sigma=np.array(SG), yh=np.array(YH), balik=np.array(balik),
                                    tinggi=np.array(tinggi), ac=ac, nama=np.array(nama))
                print(ke.name, "MAE %.2f" % np.abs(np.array(YH) - ac).mean(), flush=True)


def _sebar(tugas):
    from src.data import transforms as T
    from src.geometry.cobb_batch import cobb_angles_batch
    l, s, f = tugas
    c = np.load(KE / ("spinal-%s-seed%d-k%d.npz" % (l, s, f))); sd = np.zeros(N)
    for i in range(N):
        rng = np.random.default_rng([LG.index(l), s, f, i, 9])
        x = c["mu"][i][None] + np.abs(c["sigma"][i]) * rng.standard_normal((1000, 68, 2))
        q = T.terapkan_titik(c["balik"][i], x.reshape(-1, 2)).reshape(-1, 68, 2)
        sd[i] = cobb_angles_batch(q, float(c["tinggi"][i]))["main"].std(ddof=1)
    return l, s, f, sd


def analisis():
    from multiprocessing import Pool
    from scipy.stats import rankdata
    import scripts.k1_analisis as A
    tugas = [(l, s, f) for l in LG for s in RENCANA[l] for f in range(5)]
    with Pool(20) as p:
        SD = {(l, s, f): sd for l, s, f, sd in p.map(_sebar, tugas, chunksize=1)}
    W = np.random.default_rng(20261207).multinomial(N, np.ones(N) / N, size=B).astype(np.float32)
    rho1 = lambda x, y: float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])  # noqa: E731
    hip, has = {h: {} for h in ("H1", "H3", "H4", "H5")}, {"n": N, "B": B, "lengan": {}}
    r0 = np.random.default_rng(11)
    for l in LG:
        acc = {k: ([], []) for k in ("sd~err", "bench", "sd~ac", "yh~err")}
        kon = {nm: {a: np.zeros(4) for a in (0.1, 0.05)} for nm in ("konstan", "ternormalisasi")}
        konB = {nm: {a: [np.zeros(B) for _ in range(4)] for a in (0.1, 0.05)} for nm in kon}
        mae = []
        for s in RENCANA[l]:
            for f in range(5):
                c = np.load(KE / ("spinal-%s-seed%d-k%d.npz" % (l, s, f))); sd = SD[l, s, f]
                yh, ac = c["yh"], c["ac"]; err = np.abs(yh - ac); mae.append(err.mean())
                for k, (x, y) in {"sd~err": (sd, err), "sd~ac": (sd, ac), "yh~err": (yh, err)}.items():
                    acc[k][0].append(rho1(x, y)); acc[k][1].append(A.rho_boot(x, y, W))
                bt, bb = [], []
                for _ in range(20):
                    z = np.abs(r0.standard_normal(N)) * sd; bt.append(rho1(sd, z)); bb.append(A.rho_boot(sd, z, W))
                acc["bench"][0].append(np.mean(bt)); acc["bench"][1].append(np.mean(bb, 0))
                for nm in kon:
                    uk = A.SKOR[nm](l, s, f, "kalibrasi"); uu = np.ones(N) if nm == "konstan" else sd
                    sc = A.g(l, s, f, "kalibrasi", "err") / uk
                    for a in (0.1, 0.05):
                        n1 = len(sc); q0 = np.sort(sc)[int(np.ceil((n1 + 1) * (1 - a))) - 1]
                        qB = A.qb(sc, A.WB[f, "kalibrasi"], a)
                        h0, hB = q0 * uu, qB[:, None] * uu[None]
                        kl = lambda h: np.minimum(yh + h, 90.0) - np.maximum(yh - h, 0.0)  # noqa: E731
                        isk = lambda h: kl(h) + (2 / a) * np.maximum(err - h, 0.0)  # noqa: E731
                        for j, (x0, xB) in enumerate(((err <= h0, err[None] <= hB), (kl(h0), kl(hB)), (isk(h0), isk(hB)))):
                            kon[nm][a][j] += x0.sum(); konB[nm][a][j] += (W * xB).sum(1)
                        kon[nm][a][3] += N; konB[nm][a][3] += W.sum(1)
        T = {k: (float(np.mean(v[0])), np.mean(v[1], 0)) for k, v in acc.items()}
        lb = lambda nm, a, j: (kon[nm][a][j] / kon[nm][a][3], konB[nm][a][j] / konB[nm][a][3])  # noqa: E731
        d4 = (lb("ternormalisasi", 0.1, 1)[0] - lb("konstan", 0.1, 1)[0], lb("ternormalisasi", 0.1, 1)[1] - lb("konstan", 0.1, 1)[1])
        hip["H1"][l] = (T["bench"][0] - T["sd~err"][0], T["bench"][1] - T["sd~err"][1]); hip["H3"][l] = (-T["sd~ac"][0], -T["sd~ac"][1])
        hip["H4"][l] = d4; hip["H5"][l] = T["yh~err"]
        has["lengan"][l] = {"MAE": round(float(np.mean(mae)), 2), **{k: [round(v[0], 4), A.ci(v[1])] for k, v in T.items()},
                            "konformal": {str(a): {nm: {"cakupan": [round(float(lb(nm, a, 0)[0]), 4), A.ci(lb(nm, a, 0)[1])],
                                                        "lebar_klip": [round(float(lb(nm, a, 1)[0]), 2), A.ci(lb(nm, a, 1)[1])],
                                                        "skor_interval": [round(float(lb(nm, a, 2)[0]), 2), A.ci(lb(nm, a, 2)[1])]}
                                                   for nm in kon} for a in (0.1, 0.05)}}
    pv, has["uji"] = [], {}
    for h, per in hip.items():
        Tv = np.array([per[l][0] for l in LG]); Bm = np.stack([per[l][1] for l in LG], 1)
        SE = Bm.std(0, ddof=1); c = np.percentile(np.abs((Bm - Bm.mean(0)) / SE).max(1), 95); has["uji"][h] = {}
        for i, l in enumerate(LG):
            p = (1 + ((Bm[:, i] - Bm[:, i].mean()) >= Tv[i]).sum()) / (B + 1)
            has["uji"][h][l] = {"T": round(float(Tv[i]), 4), "simultan95": [round(float(Tv[i] - c * SE[i]), 4), round(float(Tv[i] + c * SE[i]), 4)], "p": float(p)}
            pv.append((p, h, l))
    pv.sort(); run = 0.0
    for j, (p, h, l) in enumerate(pv):
        run = max(run, min(1.0, p * (len(pv) - j))); has["uji"][h][l]["p_holm20"] = round(run, 5)
    has["lolos"] = {h: int(sum(has["uji"][h][l]["p_holm20"] <= .05 for l in LG)) for h in hip}
    (AKAR / "results" / ("%s-spinal.json" % PUTARAN)).write_text(json.dumps(has, indent=1) + "\n")
    print(json.dumps({"lolos": has["lolos"], **{l: {k: has["lengan"][l][k] for k in ("MAE", "sd~err", "bench")} for l in LG}}, indent=1))


if __name__ == "__main__":
    {"prediksi": prediksi, "analisis": analisis}[sys.argv[1]]()
