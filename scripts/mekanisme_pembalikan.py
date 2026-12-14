"""Dari mana pembalikan sinyal kesulitan berasal? -- mekanisme hasil negatif.

    python scripts/mekanisme_pembalikan.py
    python scripts/mekanisme_pembalikan.py --derau 5 10 20 40 80 --cuplikan 400

Persoalannya. Ketidakpastian yang dirambatkan berkorelasi NEGATIF dengan
keparahan kurva (rho = -0,411 pada lengan dasar) sementara galat sudut
berkorelasi POSITIF (+0,249). Jadi rho ~ 0 antara ketidakpastian dan galat
bukan "tidak informatif": ia dua efek nyata yang saling meniadakan. Pertanyaan
yang tersisa adalah APA yang membalik tandanya.

Dua penjelasan sudah DIGUGURKAN oleh data proyek ini sendiri:

  1. Ketidakstabilan cabang. `frac_cabang_beda` tidak berhubungan dengan galat
     sudut mana pun (rho -0,007 / +0,045 / +0,035, semua p > 0,48). Itu fakta
     menarik tentang definisinya, bukan penjelasan galatnya. [temuan A9]
  2. Seri argmax. Tinjauan mengusulkan bahwa pada sudut kecil banyak pasangan
     vertebra nyaris seri, sehingga perturbasi memindah argmax dan sd
     membesar. Diuji langsung: MARGIN argmax (selisih antara selisih-kemiringan
     terbesar dan terbesar kedua) tidak berhubungan sama sekali dengan sd
     (rho = -0,006, p = 0,92), meskipun margin memang tumbuh dengan keparahan
     (+0,233). Kalau mekanismenya benar, margin harus meramalkan sd. Tidak.

Yang diuji di sini adalah penjelasan ketiga, dan ia TIDAK memerlukan model
sama sekali: mungkin definisinya sendiri yang membalik tandanya. Landmark
ACUAN diganggu derau Gaussian ISOTROPIK berskala TETAP -- derau yang menurut
konstruksinya tidak membawa satu bit pun informasi tentang kesulitan citra --
lalu sd sudut hasilnya dikorelasikan dengan sudut acuannya.

Kalau sd menurun terhadap keparahan padahal derau masukannya seragam, maka
pembalikan itu sifat definisi sudut Cobb pada rezim derau tersebut, bukan
kegagalan kepala varians, bukan pula artefak pelatihan.

Yang membuat ini penting bagi klaim naskah: pengaruhnya BERGANTUNG AMPLITUDO.
Pada derau kecil tidak ada pembalikan; pada derau sebesar galat model ini
pembalikannya kuat. Keterbatasannya karena itu milik REZIM, bukan milik
definisi secara mutlak -- dan memperbaiki akurasi landmark adalah jalan
keluarnya, bukan sekadar pekerjaan sampingan.

Keluaran: results/mekanisme-pembalikan.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.data.dataset import DatasetCobb  # noqa: E402
from src.geometry.cobb import cobb_angles  # noqa: E402
from scripts.train_baseline import tinggi_citra  # noqa: E402


def margin_argmax(pts: np.ndarray) -> tuple[float, float]:
    """(sudut utama, margin argmax) dalam derajat, dari 68 landmark piksel.

    Margin = selisih antara selisih-kemiringan TERBESAR dan terbesar kedua
    pada pasangan vertebra yang berbeda. Margin kecil berarti banyak pasangan
    nyaris seri, sehingga argmax mudah berpindah di bawah perturbasi.
    """
    q = pts.reshape(17, 4, 2)
    kiri = (q[:, 0] + q[:, 2]) / 2
    kanan = (q[:, 1] + q[:, 3]) / 2
    v = kanan - kiri
    n = np.linalg.norm(v, axis=1, keepdims=True)
    kos = np.clip((v @ v.T) / (n @ n.T), 0.0, 1.0)
    A = np.degrees(np.arccos(kos))
    i, j = np.unravel_index(np.argmax(A), A.shape)
    puncak = float(A[i, j])
    B = A.copy()
    B[i, j] = B[j, i] = -1.0
    return puncak, puncak - float(B.max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--derau", type=float, nargs="+",
                    default=[5.0, 10.0, 20.0, 40.0, 80.0],
                    help="simpangan baku derau isotropik, PIKSEL ASLI")
    ap.add_argument("--cuplikan", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261102)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)

    # Sudut acuan dan margin dihitung sekali; keduanya tidak bergantung derau.
    acuan, margin, tinggi, titik = [], [], [], []
    for t in range(len(ds)):
        b = ds[t]
        p = np.asarray(b["titik_asli"], np.float64)
        h = float(tinggi_citra(b["nama"]))
        pk, mg = margin_argmax(p)
        acuan.append(pk); margin.append(mg); tinggi.append(h); titik.append(p)
    acuan = np.asarray(acuan); margin = np.asarray(margin)

    r_mg = spearmanr(margin, acuan)
    hasil = {
        "n_citra": len(ds), "cuplikan": a.cuplikan, "seed": a.seed,
        "sudut_acuan": {"median": float(np.median(acuan)),
                        "min": float(acuan.min()), "maks": float(acuan.max())},
        "margin_argmax": {"median": float(np.median(margin)),
                          "min": float(margin.min()),
                          "maks": float(margin.max()),
                          "rho_vs_sudut_acuan": float(r_mg.statistic),
                          "p_vs_sudut_acuan": float(r_mg.pvalue)},
        "derau": [],
    }

    print("Pembalikan sinyal kesulitan dari GEOMETRI saja")
    print("%d citra uji, %d cuplikan per citra, derau isotropik seragam\n"
          % (len(ds), a.cuplikan))
    print("  %8s  %18s  %9s %9s %9s %9s %8s"
          % ("derau", "rho(acuan, sd)", "sd med", "sd <30", "sd 30-60",
             "sd >60", "plafon"))
    print("  " + "-" * 82)

    for d in a.derau:
        sdv, plafon = [], []
        for p, h in zip(titik, tinggi):
            s = np.array([cobb_angles(p + rng.normal(0.0, d, p.shape), h)["main"]
                          for _ in range(a.cuplikan)])
            sdv.append(float(np.std(s, ddof=1)))
            # Rumus resmi menjepit kosinusnya, sehingga sudut tidak dapat
            # melewati 90 derajat. Pada derau besar cuplikan menumpuk di sana
            # dan sd-nya RUNTUH karena terpotong, bukan karena yakin. Fraksi
            # ini memisahkan rezim yang masih bermakna dari yang sudah jenuh.
            plafon.append(float((s > 89.0).mean()))
        sdv = np.asarray(sdv)
        frac_plafon = float(np.mean(plafon))
        r = spearmanr(acuan, sdv)

        def med(m):
            return float(np.median(sdv[m])) if m.any() else float("nan")
        baris = {"derau_px": d, "rho": float(r.statistic), "p": float(r.pvalue),
                 "sd_median": float(np.median(sdv)),
                 "sd_ringan": med(acuan < 30),
                 "sd_sedang": med((acuan >= 30) & (acuan <= 60)),
                 "sd_berat": med(acuan > 60),
                 "rho_margin_vs_sd": float(spearmanr(margin, sdv).statistic),
                 "frac_cuplikan_di_plafon_90": frac_plafon}
        hasil["derau"].append(baris)
        print("  %6.0f px  %+8.3f (p=%.0e)  %9.2f %9.2f %9.2f %9.2f %7.1f%%"
              % (d, baris["rho"], baris["p"], baris["sd_median"],
                 baris["sd_ringan"], baris["sd_sedang"], baris["sd_berat"],
                 100 * frac_plafon))

    # Uji langsung hipotesis seri-argmax pada MODEL, bukan pada simulasi.
    # Kalau perturbasi memindah argmax di antara pasangan yang nyaris seri,
    # margin acuan harus meramalkan sd Monte Carlo yang BENAR-BENAR diukur.
    # Lima seed lengan dasar digabung; margin dipetakan lewat nama berkas
    # karena urutan citra uji sama tiap seed tetapi tidak dijamin demikian.
    peta_margin = {b["nama"]: m for b, m in zip((ds[t] for t in range(len(ds))),
                                                margin)}
    mg_gab, sd_gab = [], []
    for s in range(5):
        f = AKAR / "results" / "t5t7" / ("dasar-seed%d.json" % s)
        if not f.exists():
            continue
        pc = json.loads(f.read_text(encoding="utf-8"))["per_citra"]
        for nama, sd in zip(pc["nama"], pc["sd_mc"]):
            if nama in peta_margin:
                mg_gab.append(peta_margin[nama])
                sd_gab.append(sd[0])
    if mg_gab:
        r_md = spearmanr(mg_gab, sd_gab)
        hasil["margin_vs_sd_model"] = {
            "n_pasangan": len(mg_gab), "rho": float(r_md.statistic),
            "p": float(r_md.pvalue),
            "catatan": "pasangan citra-seed; citra uji sama dipakai ulang "
                       "tiap seed, jadi p ini optimistis"}
        print()
        print("  Margin argmax vs sd MC MODEL (5 seed, %d pasangan): "
              "rho = %+.3f (p = %.2f)"
              % (len(mg_gab), r_md.statistic, r_md.pvalue))

    (AKAR / "results" / "mekanisme-pembalikan.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("  Margin argmax vs sudut acuan: rho = %+.3f (p = %.1e)"
          % (r_mg.statistic, r_mg.pvalue))
    print("  Margin argmax vs sd simulasi: %s"
          % ", ".join("%.0fpx %+.3f" % (b["derau_px"], b["rho_margin_vs_sd"])
                      for b in hasil["derau"]))
    print()
    print("  Bacaan. Deraunya seragam menurut konstruksi, jadi ia tidak membawa")
    print("  informasi kesulitan apa pun. Setiap rho negatif di kolom kedua")
    print("  dihasilkan DEFINISI SUDUTNYA, bukan oleh model. Dan karena ia")
    print("  menguat terhadap amplitudo derau, keterbatasannya milik REZIM")
    print("  galat landmark tertentu -- bukan milik definisi secara mutlak.")
    print("\ntersimpan: results/mekanisme-pembalikan.json")


if __name__ == "__main__":
    main()
