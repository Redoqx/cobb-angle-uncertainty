"""E3 -- bootstrap berbasis identitas citra untuk korelasi ketidakpastian-galat.

    conda run -n skoliosis python -I scripts/e3_bootstrap_citra.py

Menjawab M4 tinjauan 16 Nov: lima seed pada 50 citra uji yang sama BUKAN 250
pengamatan bebas. Protokol: review/protokol_eksperimen_lanjutan_*.md Bagian 7;
gerbang tafsir: Gate B roadmap.

RANCANGAN (ditetapkan sebelum hasil dilihat, 16 Nov 2026)

  Statistik
    rho_s  Spearman antara skor ketidakpastian dan galat sudut absolut pada 50
           citra uji, untuk seed s. Empat varian:
             tiga   rerata sd_mc tiga sudut lawan rerata galat tiga sudut --
                    ini statistik klaim adaptivitas naskah (Bagian IV-D,
                    `korelasi.rerata_tiga_sudut` di JSON);
             utama, atas, bawah   per sudut.
    T      rerata rho_s atas lima seed. BUKAN rho gabungan 250 pasangan.

  Bootstrap
    B = 5000, benih 20261116. Satu replikasi mencuplik ulang 50 ID citra
    dengan pengembalian, dan SEMUA seed serta SEMUA lengan memakai indeks
    yang sama -- jadi selisih antar-lengan berpasangan. CI persentil 95%.

  Lengan
    Himpunan Windows (sumber angka naskah): hetero `seed*`, `dropout-*`,
    `ensemble-*`. Himpunan Linux (dasar E1): `dasar-*`, `m-dropout-*`,
    `m-ensemble-*`. Sekunder: `plafon`, `p-resnet` (Linux).
    Ensemble: kelima barisnya berbagi empat anggota dan hanya berbeda benih
    MC, jadi T ensemble adalah rerata atas benih MC, bukan atas pelatihan.

  Tafsir (Gate B)
    Tidak ada margin kesetaraan dan tidak ada klaim "terbukti tidak
    adaptif". Yang dilaporkan: apakah CI 95% masih memuat rho = +0,3
    (korelasi sedang, dipakai hanya sebagai patokan baca). Bila ya, rumusan
    yang sah adalah "no reliable evidence of adaptive ranking on this test
    set", bukan "proven non-adaptive".

  Pelengkap
    - rho gabungan 250 pasangan dengan p naif, lawan CI bootstrap-citranya,
      untuk menunjukkan apa yang diabaikan p naif;
    - leave-one-image-out: rentang T bila satu citra dibuang bergiliran;
    - CI per seed.

Pemeriksaan bawaan: rho yang dihitung ulang dari `per_citra` harus sama
dengan `korelasi.*` di JSON. Kalau tidak, skrip berhenti.

Keluaran: results/e3-bootstrap.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

T5 = AKAR / "results" / "t5t7"
B, BENIH, PATOKAN = 5000, 20261116, 0.30
VARIAN = ("tiga", "utama", "atas", "bawah")
HIMPUNAN = {
    "windows": {"hetero": "seed%d", "dropout": "dropout-seed%d",
                "ensemble": "ensemble-seed%d"},
    "linux": {"hetero": "dasar-seed%d", "dropout": "m-dropout-seed%d",
              "ensemble": "m-ensemble-seed%d"},
    "linux-sekunder": {"plafon": "plafon-seed%d", "p-resnet": "p-resnet-seed%d"},
}
PASANGAN = (("hetero", "dropout"), ("hetero", "ensemble"), ("dropout", "ensemble"))


def muat(pola: str):
    """skor (5, 50, 4) dan galat (5, 50, 4) untuk empat varian; nama citra."""
    skor, galat, nama0 = [], [], None
    for s in range(5):
        d = json.loads((T5 / ((pola % s) + ".json")).read_text())
        pc = d["per_citra"]
        nama = list(pc["nama"])
        if nama0 is None:
            nama0 = nama
        elif nama != nama0:
            raise SystemExit("urutan citra beda antar-seed: %s" % pola)
        sd = np.asarray(pc["sd_mc"], np.float64)                     # 50 x 3
        g = np.abs(np.asarray(pc["sudut_pred"]) - np.asarray(pc["sudut_acuan"]))
        skor.append(np.column_stack([sd.mean(1), sd]))
        galat.append(np.column_stack([g.mean(1), g]))
        # Pemeriksaan: sama dengan statistik yang dikutip naskah.
        k = d["korelasi"]
        for j, kunci in ((0, "rerata_tiga_sudut"), (1, "sudut_utama")):
            r = spearmanr(skor[-1][:, j], galat[-1][:, j]).statistic
            if abs(r - k[kunci]["spearman"]) > 1e-9:
                raise SystemExit("%s seed %d: rho %s %.6f != JSON %.6f"
                                 % (pola, s, kunci, r, k[kunci]["spearman"]))
    return np.stack(skor), np.stack(galat), nama0


def spearman_baris(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman per baris terakhir; x, y (..., n). Peringkat rata-rata untuk seri."""
    rx = rankdata(x, axis=-1)
    ry = rankdata(y, axis=-1)
    rx -= rx.mean(-1, keepdims=True)
    ry -= ry.mean(-1, keepdims=True)
    return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def statistik_T(skor, galat, idx) -> np.ndarray:
    """T (rerata rho antar-seed) untuk tiap baris indeks; hasil (R, 4)."""
    # skor[:, idx] -> (5, R, 50, 4)
    xs = np.moveaxis(skor[:, idx], -1, 0)        # (4, 5, R, 50)
    ys = np.moveaxis(galat[:, idx], -1, 0)
    rho = spearman_baris(xs, ys)                 # (4, 5, R)
    return rho.mean(1).T                         # (R, 4)


def ringkas(nilai: np.ndarray) -> dict:
    lo, hi = np.percentile(nilai, [2.5, 97.5])
    return {"ci95": [float(lo), float(hi)]}


def main() -> None:
    rng = np.random.default_rng(BENIH)
    idx_boot = rng.integers(0, 50, size=(B, 50))
    idx_asli = np.arange(50)[None, :]
    idx_loo = np.array([np.delete(np.arange(50), i) for i in range(50)])

    data, hasil = {}, {"rancangan": {"B": B, "benih": BENIH, "ci": "persentil 95%",
                                     "statistik": "rerata rho Spearman antar 5 seed",
                                     "patokan_baca": PATOKAN},
                       "lengan": {}, "selisih_berpasangan": {}}
    nama_rujukan = None
    for himpunan, lengan in HIMPUNAN.items():
        for nm, pola in lengan.items():
            skor, galat, nama = muat(pola)
            if nama_rujukan is None:
                nama_rujukan = nama
            elif nama != nama_rujukan:
                raise SystemExit("himpunan citra uji beda: %s" % pola)
            kunci = "%s/%s" % (himpunan, nm)
            data[kunci] = (skor, galat)

            T0 = statistik_T(skor, galat, idx_asli)[0]
            Tb = statistik_T(skor, galat, idx_boot)
            Tl = statistik_T(skor, galat, idx_loo)
            per_seed = spearman_baris(np.moveaxis(skor, -1, 0),
                                      np.moveaxis(galat, -1, 0))   # (4, 5)
            per_seed_b = spearman_baris(np.moveaxis(skor[:, idx_boot], -1, 0),
                                        np.moveaxis(galat[:, idx_boot], -1, 0))  # (4,5,B)
            # rho gabungan 250 pasangan: p naif lawan bootstrap-citra
            gab = {}
            for j, v in enumerate(VARIAN):
                r = spearmanr(skor[:, :, j].ravel(), galat[:, :, j].ravel())
                xb = skor[:, idx_boot, j].transpose(1, 0, 2).reshape(B, -1)
                yb = galat[:, idx_boot, j].transpose(1, 0, 2).reshape(B, -1)
                gab[v] = {"rho": float(r.statistic), "p_naif_n250": float(r.pvalue),
                          **ringkas(spearman_baris(xb, yb))}
            hasil["lengan"][kunci] = {v: {
                "T": float(T0[j]),
                "sd_antar_seed": float(per_seed[j].std(ddof=1)),
                **ringkas(Tb[:, j]),
                "ci_memuat_patokan": bool(np.percentile(Tb[:, j], 97.5) >= PATOKAN),
                "ci_memuat_nol": bool(np.percentile(Tb[:, j], 2.5) <= 0
                                      <= np.percentile(Tb[:, j], 97.5)),
                "loo_rentang": [float(Tl[:, j].min()), float(Tl[:, j].max())],
                "per_seed": [{"rho": float(per_seed[j, s]),
                              **ringkas(per_seed_b[j, s])} for s in range(5)],
                "gabungan_250": gab[v]} for j, v in enumerate(VARIAN)}

    # selisih berpasangan dalam tiap himpunan utama, indeks bootstrap sama
    for himpunan in ("windows", "linux"):
        for a, b in PASANGAN:
            sa, ga = data["%s/%s" % (himpunan, a)]
            sb, gb = data["%s/%s" % (himpunan, b)]
            d0 = statistik_T(sa, ga, idx_asli)[0] - statistik_T(sb, gb, idx_asli)[0]
            db = statistik_T(sa, ga, idx_boot) - statistik_T(sb, gb, idx_boot)
            hasil["selisih_berpasangan"]["%s/%s-%s" % (himpunan, a, b)] = {
                v: {"selisih": float(d0[j]), **ringkas(db[:, j]),
                    "ci_memuat_nol": bool(np.percentile(db[:, j], 2.5) <= 0
                                          <= np.percentile(db[:, j], 97.5))}
                for j, v in enumerate(VARIAN)}

    # ---- cetak
    print("E3 -- bootstrap citra, B = %d, CI persentil 95%%, T = rerata rho 5 seed\n" % B)
    print("%-26s %-6s %8s  %-19s %-6s %-17s %s"
          % ("lengan", "varian", "T", "CI 95%", "+0,3?", "LOO", "gabungan250 (p naif | CI)"))
    for kunci, per in hasil["lengan"].items():
        for v in VARIAN:
            r = per[v]
            g = r["gabungan_250"]
            print("%-26s %-6s %+8.3f  [%+.3f, %+.3f]  %-6s [%+.3f, %+.3f]  %+.3f (p=%.2f | [%+.3f, %+.3f])"
                  % (kunci, v, r["T"], *r["ci95"], "ya" if r["ci_memuat_patokan"] else "tidak",
                     *r["loo_rentang"], g["rho"], g["p_naif_n250"], *g["ci95"]))
        print()
    print("Selisih berpasangan (varian 'tiga' dan 'utama')")
    for kunci, per in hasil["selisih_berpasangan"].items():
        print("  %-28s tiga %+.3f [%+.3f, %+.3f]   utama %+.3f [%+.3f, %+.3f]"
              % (kunci, per["tiga"]["selisih"], *per["tiga"]["ci95"],
                 per["utama"]["selisih"], *per["utama"]["ci95"]))

    keluar = AKAR / "results" / "e3-bootstrap.json"
    keluar.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print("\nditulis", keluar.relative_to(AKAR))


if __name__ == "__main__":
    main()
