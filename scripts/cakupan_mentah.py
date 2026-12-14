"""Cakupan interval MENTAH, sebelum penyesuaian conformal -- T15 dan batasan B4.

    python scripts/cakupan_mentah.py

Untuk apa angka ini. Section Metode menolak menyimpulkan arah bias kovarians
diagonal dari tanda korelasi, dan mengukurnya saja: bila interval mentah
menutup KURANG dari tingkat nominalnya, sebaran yang dirambatkan terlalu
sempit, bukan konservatif. Itulah satu-satunya pembenaran naskah atas arah
bias tersebut, jadi angkanya tidak boleh berasal dari hitungan sekali pakai.

Dua interval mentah dilaporkan, dan keduanya TIDAK boleh dipertukarkan:

  z        interval Gauss dugaan +- z * u_m. Inilah bentuk yang dikutip
           Section Metode ("the raw +- z u_m interval covers 0.836 of the main
           angles at the nominal 0.90 level").
  kuantil  kuantil empiris langsung atas T cuplikan Monte Carlo. Ia tidak
           mengandaikan kenormalan, jadi ia lebih setia pada sebaran yang
           benar-benar dirambatkan -- termasuk kebimodalannya di dekat ambang
           cabang -- dan angkanya berbeda.

Keduanya dilaporkan per sudut, bukan hanya dirata-ratakan, sebab sudut utama
berperilaku lain dari sudut kedua dan ketiga: hanya sudut utama yang dipakai
keputusan klinis, dan hanya ia yang ditentukan maksimum atas 17x17 pasangan.

Yang TIDAK boleh disimpulkan dari sini. Cakupan mentah yang rendah mengukur
bahwa sebaran rambatan terlalu sempit; ia tidak memisahkan sebab-sebabnya
(kovarians diagonal, jepitan log-varians di lantai, atau sigma yang kurang
terkalibrasi sejak kepala). Ketiganya dapat menyebabkannya bersama-sama.

Keluaran: results/cakupan-mentah.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LENGAN = ("dasar", "plafon", "p-resnet", "m-kurasi", "m-dropout", "m-ensemble")


def baca(tag: str, n: int = 5) -> list[dict]:
    out = []
    for s in range(n):
        f = AKAR / "results/t5t7" / ("%s-seed%d.json" % (tag, s))
        if f.exists():
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lengan", nargs="+", default=list(LENGAN))
    ap.add_argument("--json", type=Path, default=AKAR / "results/cakupan-mentah.json")
    arg = ap.parse_args()

    hasil: dict = {"per_lengan": {}}
    kurang = []
    for tag in arg.lengan:
        r = baca(tag)
        if not r:
            print("%-12s belum ada hasil" % tag)
            continue
        if "picp_z_mentah_90" not in r[0].get("mc", {}):
            kurang.append(tag)
            continue
        blok = {}
        print("=" * 78)
        print("%s  (n = %d seed)" % (tag, len(r)))
        print("  %-10s %-8s %-24s %s"
              % ("interval", "nominal", "PICP per sudut", "serentak"))
        for bentuk, kunci in (("z", "picp_z_mentah_%d"),
                              ("kuantil", "picp_kuantil_mentah_%d")):
            for t in (90, 95):
                a = np.array([d["mc"][kunci % t] for d in r])
                ser = np.array([d["mc"]["cakupan_serentak_%s_mentah_%d"
                                        % ("z" if bentuk == "z" else "kuantil", t)]
                                for d in r])
                blok["%s_%d" % (bentuk, t)] = {
                    "picp_per_sudut": [float(x) for x in a.mean(axis=0)],
                    "picp_sd_per_sudut": [float(x) for x in a.std(axis=0, ddof=1)]
                    if len(r) > 1 else [0.0] * a.shape[1],
                    "picp_rerata_tiga": float(a.mean()),
                    "cakupan_serentak": float(ser.mean())}
                print("  %-10s %-8s %-24s %.3f"
                      % (bentuk, "0,%d" % t,
                         " ".join("%.3f" % x for x in a.mean(axis=0)),
                         ser.mean()))
        hasil["per_lengan"][tag] = blok
        u90 = blok["z_90"]["picp_per_sudut"][0]
        u95 = blok["z_95"]["picp_per_sudut"][0]
        arah = "TERLALU SEMPIT" if (u90 < 0.90 and u95 < 0.95) else "tidak satu arah"
        print("  sudut utama, interval z: %.3f (nominal 0,90) dan %.3f "
              "(nominal 0,95) -> %s" % (u90, u95, arah))
        blok["arah_sudut_utama"] = arah

    if kurang:
        print()
        print("Lengan ini belum punya medan cakupan mentah di JSON-nya: %s"
              % ", ".join(kurang))
        print("Jalankan ulang scripts/eval_uncertainty.py untuknya; medan itu "
              "baru ditambahkan 4 Nov 2026.")
        hasil["tanpa_medan"] = kurang

    arg.json.parent.mkdir(parents=True, exist_ok=True)
    arg.json.write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("\ntertulis: %s" % arg.json)


if __name__ == "__main__":
    main()
