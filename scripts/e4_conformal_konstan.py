"""E4 -- apakah skor ketidakpastian menambah nilai di atas interval lebar konstan?

    conda run -n skoliosis python -I scripts/e4_conformal_konstan.py

Protokol: review/protokol_eksperimen_lanjutan_*.md Bagian 8. Menjawab M5
tinjauan 16 Nov (nilai tambah sigma terhadap baseline residu mutlak).

RANCANGAN (ditetapkan sebelum hasil dilihat, 16 Nov 2026)

  Dua metode, dugaan titik SAMA, kalibrasi per sudut pada set kalibrasi
  (n = 100), uji beku (n = 50), alpha = 0,10 dan 0,05:
    mutlak          r = |y - yhat|,            C = yhat +- q
    ternormalisasi  r = |y - yhat| / (u + eps), C = yhat +- q u
  u = sd_mc sudut dari propagasi MC (skor naskah). Kuantil conformal
  ceil((n+1)(1-alpha)), dari src/uncertainty/conformal.py apa adanya.

  Ukuran
    PICP, MPIW, dan selisih MPIW (ternormalisasi - mutlak), per sudut.
    Cakupan per tertil keparahan (sudut acuan utama set uji) -- DESKRIPTIF,
      tidak dijamin oleh conformal.
    Risiko selektif: citra dirujuk menurut u menurun; MAE sudut utama pada
      citra yang tersisa, untuk rujukan 10/20/30/50%. Interval mutlak
      memberi skor konstan, jadi pembandingnya adalah urutan acak (MAE
      tetap = MAE keseluruhan) dan oracle (urut menurut galat sebenarnya).
      Ringkasan: AURC (rerata MAE tersisa atas rujukan 0..90%, langkah 1
      citra) relatif terhadap acak -- negatif berarti u membantu.

  Ringkasan & ketidakpastian
    T = rerata atas 5 seed.
    (1) Bootstrap UJI: 5000 replikasi atas ID citra uji, indeks sama untuk
        semua seed dan kedua metode (berpasangan), q tetap. Semua lengan.
    (2) Bootstrap GANDA (lengan Linux saja, karena butuh sd_mc kalibrasi
        dari cache): 2000 replikasi, ID kalibrasi dan ID uji dicuplik ulang
        bersama, q di-fit ulang per replikasi. Ini menangkap derau kuantil
        dari n = 100.
  Lengan: Windows (naskah) hetero/dropout/ensemble; Linux dasar/m-dropout/
  m-ensemble/plafon/p-resnet.

Pemeriksaan bawaan: PICP dan MPIW yang dihitung ulang dari per_citra + q
harus sama dengan blok `conformal` JSON; untuk lengan Linux, sd_mc
kalibrasi dari cache (rng(seed), jalur `rambatkan`) harus memberi q yang
sama dengan JSON. Bila tidak, skrip berhenti.

Keluaran: results/e4-conformal-konstan.json
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402

from src.uncertainty.conformal import EPS, kuantil_conformal  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN, cuplik_sudut  # noqa: E402

T5 = AKAR / "results" / "t5t7"
CACHE = AKAR / "results" / "e1-cache"
B_UJI, B_GANDA, BENIH = 5000, 2000, 20261116
TINGKAT = (90, 95)
RUJUK = (0.10, 0.20, 0.30, 0.50)
LENGAN = {
    "windows/hetero": ("seed%d", None),
    "windows/dropout": ("dropout-seed%d", None),
    "windows/ensemble": ("ensemble-seed%d", None),
    "linux/hetero": ("dasar-seed%d", "dasar"),
    "linux/dropout": ("m-dropout-seed%d", "m-dropout"),
    "linux/ensemble": ("m-ensemble-seed%d", "m-ensemble"),
    "linux/plafon": ("plafon-seed%d", "plafon"),
    "linux/p-resnet": ("p-resnet-seed%d", "p-resnet"),
}


def sd_kalibrasi(tugas):
    """sd_mc set kalibrasi persis seperti `rambatkan(kal, T, seed)`."""
    cache, seed = tugas
    c = np.load(CACHE / ("%s-seed%d.npz" % (cache, seed)), allow_pickle=False)
    rng = np.random.default_rng(seed)
    sd = []
    for i in range(len(c["kalibrasi_tinggi"])):
        cup, _ = cuplik_sudut(c["kalibrasi_mu"][i], c["kalibrasi_sigma"][i],
                              c["kalibrasi_balik"][i], c["kalibrasi_tinggi"][i],
                              n=T_CUPLIKAN, rng=rng)
        sd.append(cup.std(axis=0, ddof=1))
    return cache, seed, np.array(sd), c["kalibrasi_sudut_pred"], c["kalibrasi_sudut_acuan"]


def q_vektor(r, alpha):
    """q per kolom; r (..., n, 3) -> (..., 3). Sama dengan kuantil_conformal."""
    n = r.shape[-2]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.full(r.shape[:-2] + (r.shape[-1],), np.inf)
    return np.sort(r, axis=-2)[..., k - 1, :]


def ukur(pred, acuan, sd, qn, qa):
    """pred/acuan/sd (..., n, 3); qn/qa (..., 3). PICP & MPIW (..., 3)."""
    lo_n, hi_n = pred - qn[..., None, :] * sd, pred + qn[..., None, :] * sd
    tn = (acuan >= lo_n) & (acuan <= hi_n)
    ta = np.abs(acuan - pred) <= qa[..., None, :]
    return {"picp_n": tn.mean(-2), "picp_a": ta.mean(-2),
            "mpiw_n": (hi_n - lo_n).mean(-2),
            "mpiw_a": np.broadcast_to(2 * qa, tn.mean(-2).shape)}


def risiko_selektif(u, g):
    """u, g (..., n). MAE tersisa saat membuang j citra teratas menurut u."""
    n = u.shape[-1]
    urut = np.argsort(-u, axis=-1, kind="stable")
    gs = np.take_along_axis(g, urut, axis=-1)
    sisa = np.cumsum(gs[..., ::-1], axis=-1)[..., ::-1]      # jumlah dari j..n
    jml = n - np.arange(n)
    return sisa / jml                                         # (..., n): buang j


def ringkas(x):
    lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
    return lo, hi


def ci(x):
    lo, hi = np.percentile(np.asarray(x), [2.5, 97.5])
    return [float(lo), float(hi)]


def main() -> None:
    rng = np.random.default_rng(BENIH)
    idx_u = rng.integers(0, 50, size=(B_UJI, 50))
    rng2 = np.random.default_rng(BENIH + 1)
    idx_gu = rng2.integers(0, 50, size=(B_GANDA, 50))
    idx_gk = rng2.integers(0, 100, size=(B_GANDA, 100))

    # sd_mc kalibrasi untuk lengan Linux, paralel
    tugas = [(c, s) for _, (_, c) in LENGAN.items() if c for s in range(5)]
    with Pool(12) as pool:
        kal = {(c, s): (sd, p, a) for c, s, sd, p, a in pool.map(sd_kalibrasi, tugas)}

    hasil = {"rancangan": {"B_uji": B_UJI, "B_ganda": B_GANDA, "benih": BENIH,
                           "rujuk": RUJUK, "statistik": "rerata atas 5 seed"},
             "lengan": {}}
    for nama, (pola, cache) in LENGAN.items():
        P, A, U, Q = [], [], [], {t: {"n": [], "a": []} for t in TINGKAT}
        for s in range(5):
            d = json.loads((T5 / ((pola % s) + ".json")).read_text())
            pc = d["per_citra"]
            P.append(pc["sudut_pred"]); A.append(pc["sudut_acuan"]); U.append(pc["sd_mc"])
            for t in TINGKAT:
                blok = d["conformal"]["tingkat_%d" % t]
                Q[t]["n"].append(blok["ternormalisasi"]["q"])
                Q[t]["a"].append(blok["mutlak"]["q"])
                m = ukur(np.array(pc["sudut_pred"]), np.array(pc["sudut_acuan"]),
                         np.array(pc["sd_mc"]), np.array(blok["ternormalisasi"]["q"]),
                         np.array(blok["mutlak"]["q"]))
                for k1, k2, mode in (("picp_n", "picp", "ternormalisasi"),
                                     ("picp_a", "picp", "mutlak"),
                                     ("mpiw_n", "mpiw", "ternormalisasi"),
                                     ("mpiw_a", "mpiw", "mutlak")):
                    if np.abs(m[k1] - np.array(blok[mode][k2])).max() > 1e-9:
                        raise SystemExit("%s seed %d %d%%: %s tidak cocok JSON" % (nama, s, t, k1))
                if cache:
                    sdk, pk, ak = kal[(cache, s)]
                    alpha = 1 - t / 100
                    r_n = np.abs(ak - pk) / (sdk + EPS)
                    r_a = np.abs(ak - pk)
                    qn = np.array([kuantil_conformal(r_n[:, j], alpha) for j in range(3)])
                    qa = np.array([kuantil_conformal(r_a[:, j], alpha) for j in range(3)])
                    if (np.abs(qn - blok["ternormalisasi"]["q"]).max() > 1e-9
                            or np.abs(qa - blok["mutlak"]["q"]).max() > 1e-9):
                        raise SystemExit("%s seed %d %d%%: q dari cache tidak cocok JSON" % (nama, s, t))
        P, A, U = np.array(P), np.array(A), np.array(U)          # (5, 50, 3)
        G = np.abs(P - A)
        out = {"tingkat": {}}
        for t in TINGKAT:
            qn, qa = np.array(Q[t]["n"]), np.array(Q[t]["a"])     # (5, 3)
            m0 = ukur(P, A, U, qn, qa)                            # (5, 3)
            # bootstrap uji: (5, B, 50, 3)
            Pb, Ab, Ub = P[:, idx_u], A[:, idx_u], U[:, idx_u]
            mb = ukur(Pb, Ab, Ub, qn[:, None], qa[:, None])       # (5, B, 3)
            blok = {}
            for j, sudut in enumerate(("utama", "atas", "bawah")):
                e = {}
                for k in ("picp_n", "picp_a", "mpiw_n", "mpiw_a"):
                    e[k] = {"T": float(m0[k][:, j].mean()),
                            "sd_antar_seed": float(m0[k][:, j].std(ddof=1)),
                            "ci_uji": ci(mb[k][:, :, j].mean(0))}
                dm = mb["mpiw_n"][:, :, j].mean(0) - mb["mpiw_a"][:, :, j].mean(0)
                e["selisih_mpiw_n_minus_a"] = {
                    "T": float((m0["mpiw_n"][:, j] - m0["mpiw_a"][:, j]).mean()),
                    "ci_uji": ci(dm),
                    "seed_positif": int(((m0["mpiw_n"][:, j] - m0["mpiw_a"][:, j]) > 0).sum())}
                blok[sudut] = e
            # cakupan per tertil keparahan (sudut acuan utama; sama di semua seed)
            batas = np.quantile(A[0, :, 0], [1 / 3, 2 / 3])
            ter = np.digitize(A[0, :, 0], batas)
            tn = (np.abs(A - P) <= qn[:, None, :] * U)[..., 0]
            ta = (np.abs(A - P) <= qa[:, None, :])[..., 0]
            blok["tertil_keparahan_utama"] = [{
                "rentang_acuan": [float(A[0, ter == b, 0].min()), float(A[0, ter == b, 0].max())],
                "n": int((ter == b).sum()),
                "picp_n": float(tn[:, ter == b].mean()), "picp_a": float(ta[:, ter == b].mean()),
                "lebar_n_rerata": float((2 * qn[:, None, 0] * U[:, ter == b, 0]).mean()),
                "lebar_a": float((2 * qa[:, 0]).mean())} for b in range(3)]
            out["tingkat"][str(t)] = blok

        # risiko selektif, sudut utama
        rs = risiko_selektif(U[..., 0], G[..., 0])               # (5, 50)
        ro = risiko_selektif(G[..., 0], G[..., 0])
        acak = G[..., 0].mean(-1, keepdims=True)
        jmax = 45                                                 # rujuk 0..90%
        aurc = (rs[:, :jmax] - acak).mean(-1)                     # (5,)
        aurc_o = (ro[:, :jmax] - acak).mean(-1)
        rsb = risiko_selektif(U[:, idx_u, 0], G[:, idx_u, 0])     # (5, B, 50)
        acb = G[:, idx_u, 0].mean(-1, keepdims=True)
        aurc_b = (rsb[..., :jmax] - acb).mean(-1).mean(0)
        out["risiko_selektif_utama"] = {
            "mae_semua": float(acak.mean()),
            "mae_tersisa": {str(f): {"u": float(rs[:, int(round(f * 50))].mean()),
                                     "oracle": float(ro[:, int(round(f * 50))].mean()),
                                     "acak": float(acak.mean())} for f in RUJUK},
            "aurc_relatif_acak": {"T": float(aurc.mean()), "ci_uji": ci(aurc_b),
                                  "seed_negatif": int((aurc < 0).sum())},
            "aurc_oracle_relatif_acak": float(aurc_o.mean())}

        # bootstrap ganda (Linux)
        if cache:
            SK = np.stack([kal[(cache, s)][0] for s in range(5)])          # (5,100,3)
            PK = np.stack([kal[(cache, s)][1] for s in range(5)])
            AK = np.stack([kal[(cache, s)][2] for s in range(5)])
            rn = np.abs(AK - PK) / (SK + EPS); ra = np.abs(AK - PK)
            gb = {}
            for t in TINGKAT:
                alpha = 1 - t / 100
                qn_b = q_vektor(rn[:, idx_gk], alpha)                       # (5,B,3)
                qa_b = q_vektor(ra[:, idx_gk], alpha)
                mb = ukur(P[:, idx_gu], A[:, idx_gu], U[:, idx_gu], qn_b, qa_b)
                gb[str(t)] = {}
                for j, sudut in enumerate(("utama", "atas", "bawah")):
                    dm = mb["mpiw_n"][:, :, j].mean(0) - mb["mpiw_a"][:, :, j].mean(0)
                    gb[str(t)][sudut] = {
                        "picp_n_ci": ci(mb["picp_n"][:, :, j].mean(0)),
                        "picp_a_ci": ci(mb["picp_a"][:, :, j].mean(0)),
                        "mpiw_n_ci": ci(mb["mpiw_n"][:, :, j].mean(0)),
                        "mpiw_a_ci": ci(mb["mpiw_a"][:, :, j].mean(0)),
                        "selisih_mpiw_ci": ci(dm),
                        "frac_replikasi_n_lebih_sempit": float((dm < 0).mean())}
            out["bootstrap_ganda"] = gb
        hasil["lengan"][nama] = out

    # ---- cetak
    print("E4 -- conformal ternormalisasi lawan mutlak (lebar konstan); T = rerata 5 seed\n")
    for nama, out in hasil["lengan"].items():
        print("== %s" % nama)
        for t in TINGKAT:
            e = out["tingkat"][str(t)]["utama"]
            d = e["selisih_mpiw_n_minus_a"]
            line = ("  %d%% utama  PICP n %.3f a %.3f | MPIW n %6.2f a %6.2f | "
                    "selisih %+6.2f [%+6.2f,%+6.2f] (seed n>a: %d/5)"
                    % (t, e["picp_n"]["T"], e["picp_a"]["T"], e["mpiw_n"]["T"], e["mpiw_a"]["T"],
                       d["T"], *d["ci_uji"], d["seed_positif"]))
            if "bootstrap_ganda" in out:
                g = out["bootstrap_ganda"][str(t)]["utama"]
                line += "  | ganda [%+6.2f,%+6.2f] P(n<a)=%.3f" % (*g["selisih_mpiw_ci"],
                                                                g["frac_replikasi_n_lebih_sempit"])
            print(line)
            for b in out["tingkat"][str(t)]["tertil_keparahan_utama"]:
                print("        tertil %5.1f-%5.1f  PICP n %.3f a %.3f  lebar n %6.2f a %6.2f"
                      % (*b["rentang_acuan"], b["picp_n"], b["picp_a"], b["lebar_n_rerata"], b["lebar_a"]))
        r = out["risiko_selektif_utama"]
        print("  selektif: MAE semua %.2f; " % r["mae_semua"] + "; ".join(
            "rujuk %d%%: u %.2f oracle %.2f" % (100 * float(f), v["u"], v["oracle"])
            for f, v in r["mae_tersisa"].items()))
        a = r["aurc_relatif_acak"]
        print("  AURC - acak: %+.3f [%+.3f,%+.3f] (seed negatif %d/5); oracle %+.3f\n"
              % (a["T"], *a["ci_uji"], a["seed_negatif"], r["aurc_oracle_relatif_acak"]))

    keluar = AKAR / "results" / "e4-conformal-konstan.json"
    keluar.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ditulis", keluar.relative_to(AKAR))


if __name__ == "__main__":
    main()
