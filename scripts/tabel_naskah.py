"""Bangkitkan isi tabel Section IV langsung dari berkas hasil JSON.

    python scripts/tabel_naskah.py            # semua tabel, bahasa Inggris
    python scripts/tabel_naskah.py --id       # versi Indonesia (koma desimal)
    python scripts/tabel_naskah.py --tabel akurasi

Alasan skrip ini ada: tiap angka di naskah harus dapat ditunjuk ke berkas JSON
asalnya (`docs/panduan-penulisan-naskah.md` Bagian 2). Menyalin angka dengan
tangan dari keluaran konsol ke LaTeX adalah satu-satunya langkah di seluruh
alur kerja ini yang tidak terperiksa, dan satu kesalahan ketik di situ tidak
akan pernah tertangkap pemeriksa mana pun.

Keluarannya ditempel ke `paper/sections/04-*.tex`. Yang dicetak hanya BARIS
tabularnya, bukan seluruh float: keterangan, catatan kaki, dan lebar kolom
tetap ditulis tangan karena itu bagian prosa, bukan data.

Versi Indonesia memakai koma desimal, sesuai `docs/ATURAN-PENULISAN.md`
Bagian 6.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

HASIL = AKAR / "results"
KOMA = False        # diisi dari argumen --id


def ang(x: float, desimal: int = 2) -> str:
    """Angka dengan koma desimal bila versi Indonesia."""
    s = "%.*f" % (desimal, x)
    return s.replace(".", ",") if KOMA else s


def pm(nilai: list[float], desimal: int = 2) -> str:
    """'rerata $\\pm$ simpangan baku' dari daftar nilai antar-seed."""
    a = np.asarray(nilai, np.float64)
    if a.size == 0:
        return "--"
    sd = a.std(ddof=1) if a.size > 1 else 0.0
    return "%s $\\pm$ %s" % (ang(a.mean(), desimal), ang(sd, desimal))


def muat(direktori: str, pola: str) -> list[dict]:
    berkas = sorted((HASIL / direktori).glob(pola))
    data = [json.loads(b.read_text(encoding="utf-8")) for b in berkas
            if "riwayat" not in b.name]
    return sorted(data, key=lambda d: d.get("seed", 0))


def ambil(data: list[dict], *jalan):
    """Kumpulkan satu nilai bersarang dari tiap seed; lewati yang tak ada."""
    keluar = []
    for d in data:
        v = d
        for k in jalan:
            if isinstance(v, dict) and k in v:
                v = v[k]
            elif isinstance(v, list) and isinstance(k, int) and k < len(v):
                v = v[k]
            else:
                v = None
                break
        if isinstance(v, (int, float)) and np.isfinite(v):
            keluar.append(float(v))
    return keluar


def n_seed(data: list[dict]) -> str:
    return "%d seed" % len(data)


# ------------------------------------------------------------------- tabel
def tabel_akurasi() -> None:
    """Akurasi: model titik tunggal (T3) vs kepala heteroskedastik (T4)."""
    t3 = muat("t3", "seed*.json")
    t4 = muat("t4", "seed*.json")
    kur = muat("t4", "kurasi-seed*.json")
    dro = muat("t4", "dropout-seed*.json")

    print("%% tabel akurasi -- sumber results/t3, results/t4 (%s / %s)"
          % (n_seed(t3), n_seed(t4)))
    baris = [
        ("Single-point (T3)", t3, "mae_utama", "mae_atas", "mae_bawah",
         "mae_gabungan", "smape", "galat_landmark_px"),
        ("Heteroscedastic (T4)", t4, "mae_utama", "mae_atas", "mae_bawah",
         "mae_gabungan", "smape", "galat_landmark_px"),
        ("MC dropout, $p=0.2$", dro, "mae_utama", "mae_atas", "mae_bawah",
         "mae_gabungan", "smape", "galat_landmark_px"),
        ("Heteroscedastic, curated labels", kur, "mae_utama", "mae_atas",
         "mae_bawah", "mae_gabungan", "smape", "galat_landmark_px")]
    for nama, data, *kunci in baris:
        if not data:
            print("%% %s: belum ada hasil" % nama)
            continue
        sel = [pm(ambil(data, k)) for k in kunci]
        print("%s & %s \\\\" % (nama, " & ".join(sel)))


def tabel_ketidakpastian() -> None:
    """Mutu ketidakpastian: cakupan, lebar, kalibrasi, korelasi."""
    sumber = [("Heteroscedastic + conformal", "seed*.json"),
              ("MC dropout + conformal", "dropout-seed*.json"),
              ("Deep ensemble + conformal", "ensemble-seed*.json")]
    print("%% tabel ketidakpastian -- sumber results/t5t7")
    for nama, pola in sumber:
        data = muat("t5t7", pola)
        if not data:
            print("%% %s: belum ada hasil" % nama)
            continue
        for tingkat in (90, 95):
            jalan = ("conformal", "tingkat_%d" % tingkat, "ternormalisasi")
            picp = ambil(data, *jalan, "picp", 0)
            lebar = ambil(data, *jalan, "mpiw", 0)
            seren = ambil(data, *jalan, "cakupan_serentak")
            print("%s & %d\\%% & %s & %s & %s \\\\"
                  % (nama, tingkat, pm(picp, 3), pm(lebar), pm(seren, 3)))
        rho_u = ambil(data, "korelasi", "sudut_utama", "spearman")
        rho_r = ambil(data, "korelasi", "rerata_tiga_sudut", "spearman")
        gk = ambil(data, "kalibrasi", "galat_kalibrasi")
        print("%% %s: Spearman utama %s | rerata-tiga %s | galat kalibrasi %s"
              % (nama, pm(rho_u, 3), pm(rho_r, 3), pm(gk, 4)))


def tabel_ternorm_vs_mutlak() -> None:
    """Apakah ketidakpastian model memberi informasi, atau hanya skala?"""
    data = muat("t5t7", "seed*.json")
    if not data:
        print("%% ternorm vs mutlak: belum ada hasil")
        return
    print("%% tabel skor ternormalisasi vs mutlak -- sumber results/t5t7")
    for tingkat in (90, 95):
        for mode, label in (("ternormalisasi", "Normalised, $|y-\\hat{y}|/\\hat{u}$"),
                            ("mutlak", "Absolute, $|y-\\hat{y}|$")):
            jalan = ("conformal", "tingkat_%d" % tingkat, mode)
            print("%s & %d\\%% & %s & %s \\\\"
                  % (label, tingkat,
                     pm(ambil(data, *jalan, "picp", 0), 3),
                     pm(ambil(data, *jalan, "mpiw", 0))))
    print("%% galat kalibrasi: ternorm %s | mutlak %s"
          % (pm(ambil(data, "kalibrasi", "galat_kalibrasi"), 4),
             pm(ambil(data, "kalibrasi_mutlak", "galat_kalibrasi"), 4)))


def tabel_subset() -> None:
    """Dekat-ambang vs jauh dari ambang."""
    data = muat("t5t7", "seed*.json")
    if not data:
        print("%% subset: belum ada hasil")
        return
    print("%% tabel subset dekat-ambang -- sumber results/t5t7")
    for kunci, label in (("gabungan", "Within $5\\dg$ of a threshold"),
                         ("jauh", "Elsewhere"),
                         ("ambang_10", "Near $10\\dg$"),
                         ("ambang_25", "Near $25\\dg$"),
                         ("ambang_45", "Near $45\\dg$")):
        n = ambil(data, "subset", kunci, "n")
        if not n:
            continue
        print("%s & %s & %s & %s & %s & %s \\\\"
              % (label, ang(np.mean(n), 1),
                 pm(ambil(data, "subset", kunci, "mae_utama")),
                 pm(ambil(data, "subset", kunci, "mae_gabungan")),
                 pm(ambil(data, "subset", kunci, "picp", 0), 3),
                 pm(ambil(data, "subset", kunci, "mpiw", 0))))


def tabel_klinis() -> None:
    """Simulasi pembacaan klinis."""
    data = muat("t5t7", "seed*.json")
    if not data:
        print("%% pembacaan klinis: belum ada hasil")
        return
    print("%% tabel pembacaan klinis -- sumber results/t5t7")
    for tingkat in (90, 95):
        j = ("pembacaan_klinis", "tingkat_%d" % tingkat)
        print("%d\\%% & %s & %s & %s & %s \\\\"
              % (tingkat,
                 pm(ambil(data, *j, "frac_ditandai"), 3),
                 pm(ambil(data, *j, "salah_kategori"), 1),
                 pm(ambil(data, *j, "salah_tertangkap"), 1),
                 pm(ambil(data, *j, "sensitivitas_tanda"), 3)))


def tabel_mc() -> None:
    """Diagnostik perambatan Monte Carlo, termasuk pelompatan cabang."""
    data = muat("t5t7", "seed*.json")
    if not data:
        print("%% diagnostik MC: belum ada hasil")
        return
    print("%% diagnostik perambatan -- sumber results/t5t7")
    print("%% sd MC per sudut: %s | %s | %s"
          % (pm(ambil(data, "mc", "sd_rerata", 0)),
             pm(ambil(data, "mc", "sd_rerata", 1)),
             pm(ambil(data, "mc", "sd_rerata", 2))))
    print("%% fraksi cuplikan pindah cabang: %s"
          % pm(ambil(data, "mc", "frac_cabang_beda_rerata"), 3))
    print("%% citra dengan cabang goyah (>5%%): %s dari %s"
          % (pm(ambil(data, "mc", "n_citra_cabang_goyah"), 1),
             ang(np.mean(ambil(data, "n_uji") or [0]), 0)))


def tabel_efisiensi() -> None:
    berkas = HASIL / "efisiensi.json"
    if not berkas.exists():
        print("%% efisiensi: belum diukur (python -m src.eval.efisiensi --json "
              "results/efisiensi.json)")
        return
    d = json.loads(berkas.read_text(encoding="utf-8"))
    print("%% tabel efisiensi -- sumber results/efisiensi.json")
    print("%% mesin: %s | torch %s" % (d["mesin"]["prosesor"],
                                       d["mesin"]["torch"]))
    print("Parameters & %s \\\\" % format(d["parameter"]["total"], ","))
    print("FLOPs per image & %s\\,G \\\\" % ang(d["gflops"], 2))
    for l in d["latensi_jaringan"]:
        print("Network inference, %d thread%s & %s\\,ms \\\\"
              % (l["utas"], "" if l["utas"] == 1 else "s",
                 "%s $\\pm$ %s" % (ang(l["rerata_ms"]), ang(l["sd_ms"]))))
    print("Preprocessing (CLAHE + letterbox) & %s\\,ms \\\\"
          % ang(d["latensi_praproses"]["rerata_ms"]))
    print("Monte Carlo propagation, $T=%d$ & %s\\,ms \\\\"
          % (d["latensi_perambatan"]["cuplikan"],
             ang(d["latensi_perambatan"]["rerata_ms"])))
    total1 = (d["latensi_jaringan"][0]["rerata_ms"]
              + d["latensi_praproses"]["rerata_ms"]
              + d["latensi_perambatan"]["rerata_ms"])
    print("Total per image, 1 thread & %s\\,ms \\\\" % ang(total1))


TABEL = {"akurasi": tabel_akurasi, "ketidakpastian": tabel_ketidakpastian,
         "ternorm": tabel_ternorm_vs_mutlak, "subset": tabel_subset,
         "klinis": tabel_klinis, "mc": tabel_mc,
         "efisiensi": tabel_efisiensi}


def main() -> None:
    global KOMA
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", action="store_true", help="koma desimal")
    ap.add_argument("--tabel", choices=sorted(TABEL), default=None)
    a = ap.parse_args()
    KOMA = a.id

    pilih = [a.tabel] if a.tabel else list(TABEL)
    for nama in pilih:
        print("%% =============================== %s" % nama)
        TABEL[nama]()
        print()


if __name__ == "__main__":
    main()
