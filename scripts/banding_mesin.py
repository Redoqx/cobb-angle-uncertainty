"""Windows lawan mesin ini, lengan demi lengan -- T16, dan B10 serta latensi.

    python scripts/banding_mesin.py

Mengapa ini ada. Bobot di belakang Tabel I dan Tabel III dilatih di sebuah
mesin Windows dan TIDAK ada di repositori ini (lihat Bagian 1
`docs/temuan-eksperimen.md`), jadi angkanya semula tidak dapat diaudit.
Seluruh keluarga itu dilatih ulang di mesin ini dengan awalan `m-`, tanpa
menimpa satu pun berkas lama, dan skrip ini membandingkan keduanya seed demi
seed.

Yang diuji. Untuk tiap keluarga: uji-t berpasangan atas lima seed yang sama.
"Mereproduksi" di sini berarti selisihnya tidak terpisahkan dari sebaran seed
-- bukan berarti angkanya identik, dan BUKAN bukti bahwa tidak ada selisih.
Dengan n = 5 daya ujinya kecil, jadi p yang besar adalah ketiadaan bukti
selisih, bukan bukti ketiadaan selisih.

Satu keluarga memang tidak mereproduksi: `ensemble`. Sebabnya dapat ditunjuk
dan bukan sekadar perbedaan mesin -- sigma ensemble ADALAH ketidaksepakatan
antar-anggota, dan himpunan anggotanya berbeda (`seed1..4` lawan
`dasar-seed1..4`). Karena itu angka ensemble adalah sifat satu himpunan
anggota, bukan sifat metode. Perhatikan juga bahwa kelima baris ensemble
memakai empat anggota yang SAMA dan hanya berbeda seed pencuplikan MC, jadi
uji berpasangan atasnya tidak sah dan p-nya dicetak hanya sebagai penanda,
diberi tanda "n=1 efektif".

Keluaran: results/banding-mesin.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

METRIK_T4 = (("MAE utama", ("mae_utama",), 2),
             ("MAE gabungan", ("mae_gabungan",), 2),
             ("SMAPE", ("smape",), 2),
             ("galat landmark px", ("galat_landmark_px",), 2),
             ("detik per jalan", ("detik",), 0))
METRIK_T7 = (("rho(sd,galat utama)", ("korelasi", "sudut_utama", "spearman"), 3),
             ("galat kalibrasi", ("kalibrasi", "galat_kalibrasi"), 4),
             ("MPIW95 utama ternorm",
              ("conformal", "tingkat_95", "ternormalisasi", "mpiw", 0), 2),
             ("frac cabang beda", ("mc", "frac_cabang_beda_rerata"), 3))
# nama keluarga, (sub, tag) Windows T4, (sub, tag) sini T4, idem T5T7
KELUARGA = (("hetero asli (Tabel I)", ("t4", None), ("t4", "dasar"),
             ("t5t7", None), ("t5t7", "dasar"), False),
            ("terkurasi (Tabel III)", ("t4", "kurasi"), ("t4", "m-kurasi"),
             ("t5t7", "kurasi"), ("t5t7", "m-kurasi"), False),
            ("titik tunggal + dropout", ("t4", "dropout"), ("t4", "m-dropout"),
             ("t5t7", "dropout"), ("t5t7", "m-dropout"), False),
            ("garis dasar T3", ("t3", None), ("t3", "m"), None, None, False),
            ("ensemble 4 anggota", None, None,
             ("t5t7", "ensemble"), ("t5t7", "m-ensemble"), True))


def muat(sub: str, tag: str | None, n: int = 5) -> list[dict]:
    out = []
    for s in range(n):
        nama = "seed%d.json" % s if tag is None else "%s-seed%d.json" % (tag, s)
        f = AKAR / "results" / sub / nama
        out.append(json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
    return out


def ambil(d: dict, jalan: tuple):
    for k in jalan:
        d = d[k]
    return float(d)


def bandingkan(nama: str, lama: list, baru: list, jalan: tuple,
               nd: int, efektif_satu: bool) -> dict | None:
    a = [d for d in lama if d is not None]
    b = [d for d in baru if d is not None]
    if len(a) < 2 or len(b) < 2:
        print("  %-24s %-20s %-20s %s" % (nama, "-", "-", "belum lengkap"))
        return None
    x = np.array([ambil(d, jalan) for d in a])
    y = np.array([ambil(d, jalan) for d in b])
    if len(x) == len(y):
        t, p = stats.ttest_rel(x, y)
        label = "t=%+.2f p=%.3f" % (t, p)
        cara = "berpasangan"
    else:
        t, p = stats.ttest_ind(x, y)
        label = "t=%+.2f p=%.3f (bebas)" % (t, p)
        cara = "bebas"
    if efektif_satu:
        label += "  [n=1 efektif, p TIDAK sah]"
    print("  %-24s %-20s %-20s %s"
          % (nama, "%.*f +- %.*f" % (nd, x.mean(), nd, x.std(ddof=1)),
             "%.*f +- %.*f" % (nd, y.mean(), nd, y.std(ddof=1)), label))
    return {"metrik": nama, "windows": [float(x.mean()), float(x.std(ddof=1))],
            "mesin_ini": [float(y.mean()), float(y.std(ddof=1))],
            "t": float(t), "p": float(p), "cara": cara,
            "p_sah": not efektif_satu}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=AKAR / "results/banding-mesin.json")
    arg = ap.parse_args()
    hasil: dict = {"keluarga": {}}

    for nama, t4a, t4b, t7a, t7b, satu in KELUARGA:
        print("=" * 92)
        print("%s   Windows -> mesin ini" % nama)
        print("  %-24s %-20s %-20s %s" % ("", "Windows", "mesin ini", "uji"))
        baris = []
        if t4a and t4b:
            la, lb = muat(*t4a), muat(*t4b)
            for n, j, nd in METRIK_T4:
                r = bandingkan(n, la, lb, j, nd, satu)
                if r:
                    baris.append(r)
        if t7a and t7b:
            ra, rb = muat(*t7a), muat(*t7b)
            for n, j, nd in METRIK_T7:
                r = bandingkan(n, ra, rb, j, nd, satu)
                if r:
                    baris.append(r)
        hasil["keluarga"][nama] = baris
        print()

    # --- B10 diulang: hetero lawan titik tunggal, di kedua mesin ------------
    print("=" * 92)
    print("B10: hetero lawan titik tunggal, di kedua mesin")
    hasil["b10"] = {}
    for tag4, tag3, label in ((None, None, "Windows"), ("dasar", "m", "mesin ini")):
        h = [d for d in muat("t4", tag4) if d]
        t = [d for d in muat("t3", tag3) if d]
        if len(h) != 5 or len(t) != 5:
            print("  %-12s belum lengkap" % label)
            continue
        x = np.array([d["mae_gabungan"] for d in t])   # titik tunggal
        y = np.array([d["mae_gabungan"] for d in h])   # hetero
        tt, w = stats.ttest_rel(x, y), stats.wilcoxon(x, y)
        balik = int((x < y).sum())
        print("  %-12s titik tunggal %.2f +- %.2f  hetero %.2f +- %.2f  "
              "t=%+.2f p=%.3f  wilcoxon p=%.3f  tanda berbalik pada %d/5 seed"
              % (label, x.mean(), x.std(ddof=1), y.mean(), y.std(ddof=1),
                 tt.statistic, tt.pvalue, w.pvalue, balik))
        hasil["b10"][label] = {
            "titik_tunggal": [float(x.mean()), float(x.std(ddof=1))],
            "hetero": [float(y.mean()), float(y.std(ddof=1))],
            "t": float(tt.statistic), "p": float(tt.pvalue),
            "wilcoxon_p": float(w.pvalue), "seed_tanda_berbalik": balik}
    print("  Kesimpulan B10 tahan bila tidak signifikan di KEDUA mesin.")

    # --- latensi ------------------------------------------------------------
    print()
    print("=" * 92)
    print("latensi, satu utas: Windows lawan mesin ini")
    print("  PILIHAN PENULIS -- ia menyentuh abstrak dan Kesimpulan di empat naskah.")
    hasil["latensi"] = {}
    for a_, b_, lbl in (("efisiensi.json", "efisiensi-linux.json", "hetero"),
                        ("efisiensi-titik-tunggal.json",
                         "efisiensi-titik-tunggal-linux.json", "titik tunggal")):
        blok = {}
        for berkas, mesin in ((a_, "windows"), (b_, "mesin_ini")):
            f = AKAR / "results" / berkas
            if not f.exists():
                print("  %-34s belum ada" % berkas)
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            j1 = [x for x in d["latensi_jaringan"] if x["utas"] == 1][0]
            tot = (j1["rerata_ms"] + d["latensi_praproses"]["rerata_ms"]
                   + d["latensi_perambatan"]["rerata_ms"])
            blok[mesin] = {"jaringan_ms": j1["rerata_ms"],
                           "praproses_ms": d["latensi_praproses"]["rerata_ms"],
                           "perambatan_ms": d["latensi_perambatan"]["rerata_ms"],
                           "total_ms": tot, "sistem": d["mesin"]["sistem"]}
            print("  %-14s %-10s jaringan %6.2f | praproses %5.2f | "
                  "perambatan %6.2f | TOTAL %6.2f ms"
                  % (lbl, mesin, j1["rerata_ms"],
                     d["latensi_praproses"]["rerata_ms"],
                     d["latensi_perambatan"]["rerata_ms"], tot))
        hasil["latensi"][lbl] = blok
    h, t = hasil["latensi"].get("hetero", {}), hasil["latensi"].get("titik tunggal", {})
    if h.get("windows") and t.get("windows") and h.get("mesin_ini") and t.get("mesin_ini"):
        uw = h["windows"]["jaringan_ms"] < t["windows"]["jaringan_ms"]
        ul = h["mesin_ini"]["jaringan_ms"] < t["mesin_ini"]["jaringan_ms"]
        print("  jaringan hetero lebih cepat dari titik tunggal? Windows: %s, "
              "mesin ini: %s" % ("ya" if uw else "tidak", "ya" if ul else "tidak"))
        if uw != ul:
            print('  URUTANNYA BERBALIK antar mesin -> klaim "cabang varians '
                  'nyaris gratis" tidak boleh digantung pada selisih sekecil itu.')
        hasil["latensi"]["urutan_berbalik_antar_mesin"] = bool(uw != ul)

    arg.json.parent.mkdir(parents=True, exist_ok=True)
    arg.json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("\ntertulis: %s" % arg.json)


if __name__ == "__main__":
    main()
