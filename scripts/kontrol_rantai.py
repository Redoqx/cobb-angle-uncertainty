"""Kontrol yang menjelaskan hasil negatif: di mata rantai mana informasinya putus?

    python scripts/kontrol_rantai.py

Rantai yang diandaikan metode ini:

    varians landmark  ->  galat landmark  ->  galat sudut

Kalau ketidakpastian sudut tidak berkorelasi dengan galat sudut, penyebabnya
bisa di mata rantai mana pun. Skrip ini memisahkan ketiganya dengan menghitung
korelasi peringkat tiap sambungan dari berkas hasil yang SUDAH ADA, tanpa
menjalankan model lagi.

Sambungan terakhir, `galat landmark -> galat sudut`, adalah kontrol yang paling
penting karena ia **tidak melibatkan ketidakpastian sama sekali**. Kalau
sambungan itu sendiri sudah putus, maka tidak ada metode ketidakpastian berbasis
landmark -- heteroskedastik, MC dropout, maupun ensemble -- yang bisa
memeringkat galat sudut, dan hasil negatifnya bersifat struktural, bukan
kegagalan satu metode.

Seluruh angka berasal dari `results/t5t7/*.json` blok `per_citra`.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

VARIAN = {"hetero": "seed*.json", "dropout": "dropout-seed*.json",
          "ensemble": "ensemble-seed*.json", "kurasi": "kurasi-seed*.json"}


def berkas(pola: str) -> list[Path]:
    semua = sorted(Path(AKAR / "results" / "t5t7").glob(pola))
    if pola == "seed*.json":
        semua = [p for p in semua
                 if not any(t in p.name for t in ("dropout", "ensemble",
                                                  "kurasi"))]
    return semua


def ringkas(nilai: list[float]) -> str:
    a = np.asarray(nilai, np.float64)
    sd = a.std(ddof=1) if a.size > 1 else 0.0
    return "%+.3f +- %.3f" % (a.mean(), sd)


def main() -> None:
    print("Korelasi peringkat Spearman tiap sambungan rantai, rerata 5 seed")
    print("(sudut utama; n = 50 citra uji per seed)")
    print()
    print("%-10s %22s %22s %22s" % ("varian", "sd_MC -> galat sudut",
                                    "sd_MC -> galat landmark",
                                    "galat landmark -> sudut"))
    print("-" * 78)
    kumpul = {}
    for nama, pola in VARIAN.items():
        a, b, c = [], [], []
        for f in berkas(pola):
            d = json.loads(f.read_text(encoding="utf-8"))
            pc = d["per_citra"]
            sd = np.array(pc["sd_mc"])[:, 0]
            galat_sudut = np.abs(np.array(pc["sudut_pred"])
                                 - np.array(pc["sudut_acuan"]))[:, 0]
            galat_px = np.array(pc["galat_px"])
            a.append(spearmanr(sd, galat_sudut).statistic)
            b.append(spearmanr(sd, galat_px).statistic)
            c.append(spearmanr(galat_px, galat_sudut).statistic)
        if not a:
            continue
        kumpul[nama] = (a, b, c)
        print("%-10s %22s %22s %22s"
              % (nama, ringkas(a), ringkas(b), ringkas(c)))

    print()
    semua_c = [v for _, _, c in kumpul.values() for v in c]
    print("Sambungan terakhir atas SELURUH varian: %s (%d jalan)"
          % (ringkas(semua_c), len(semua_c)))
    print()
    print("Bacaan: sambungan terakhir tidak melibatkan ketidakpastian sama")
    print("sekali. Kalau ia mendekati nol, galat landmark rerata memang tidak")
    print("memeringkat galat sudut, sehingga tidak ada metode ketidakpastian")
    print("berbasis landmark yang dapat melakukannya.")


if __name__ == "__main__":
    main()
