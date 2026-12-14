"""T7 - pengukuran efisiensi: jumlah parameter, FLOPs, dan latensi CPU.

    python -m src.eval.efisiensi                 # ukur dan cetak
    python -m src.eval.efisiensi --json berkas   # simpan juga

Keputusan K9: diukur di CPU, dengan 1 utas dan 4 utas, pemanasan 20 citra,
lalu rerata 100 ulangan. Alasan pembatasan utas: mesin pengukur (i7-13700HX,
16 inti) jauh di atas perangkat sasaran di fasilitas kesehatan terbatas, jadi
angka "pakai semua inti" akan menyesatkan ke arah yang menguntungkan klaim
sendiri. Angka satu-utas juga tidak bergantung jumlah inti mesin pengukur,
sehingga dapat dibandingkan orang lain di mesin lain.

Yang diukur adalah inferensi jaringan SAJA pada satu citra yang sudah berada
di memori sebagai tensor. Dilaporkan terpisah dari biaya praproses (CLAHE dan
letterbox) dan biaya perambatan Monte Carlo, karena ketiganya dapat
dianggarkan dan dioptimasi secara terpisah. Menjumlahkannya diam-diam menjadi
satu angka "latensi" adalah cara paling mudah membuat klaim efisiensi yang
tidak dapat diperiksa.

FLOPs dihitung dengan `torch.utils.flop_counter`, yang menghitung perkalian
dan penambahan sebagai satu MAC = 2 FLOPs. Angkanya dilaporkan apa adanya
beserta konvensi itu, karena pustaka lain memakai konvensi lain dan selisih
dua kali lipat antar-terbitan sering kali hanya soal ini.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import src.runtime  # noqa: F401  WAJIB sebelum NumPy dan torch

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.transforms import (CLAHE_CLIP, CLAHE_PETAK, LEBAR_KANVAS,
                                 TINGGI_KANVAS, clahe, matriks_letterbox, warp)
from src.models.landmark_net import JaringanLandmark, jumlah_parameter
from src.uncertainty.propagate import T_CUPLIKAN, cuplik_sudut

PEMANASAN = 20
ULANGAN = 100
UTAS = (1, 4)


def flops_model(model: torch.nn.Module) -> dict:
    """FLOPs satu inferensi pada masukan 1 x 1 x 1024 x 384."""
    from torch.utils.flop_counter import FlopCounterMode

    model = model.eval()
    x = torch.zeros(1, 1, TINGGI_KANVAS, LEBAR_KANVAS)
    penghitung = FlopCounterMode(display=False)
    with penghitung, torch.no_grad():
        model(x)
    total = penghitung.get_total_flops()
    return {"flops": int(total), "gflops": total / 1e9,
            "konvensi": "1 MAC = 2 FLOPs (torch.utils.flop_counter)"}


def latensi_cpu(model: torch.nn.Module, utas: int,
                pemanasan: int = PEMANASAN,
                ulangan: int = ULANGAN) -> dict:
    """Latensi inferensi satu citra, milidetik, pada jumlah utas tertentu."""
    sebelum = torch.get_num_threads()
    torch.set_num_threads(utas)
    model = model.eval().to("cpu")
    x = torch.rand(1, 1, TINGGI_KANVAS, LEBAR_KANVAS)
    try:
        with torch.no_grad():
            for _ in range(pemanasan):
                model(x)
            waktu = []
            for _ in range(ulangan):
                t0 = time.perf_counter()
                model(x)
                waktu.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(sebelum)
    w = np.array(waktu)
    return {"utas": utas, "rerata_ms": float(w.mean()),
            "sd_ms": float(w.std(ddof=1)), "median_ms": float(np.median(w)),
            "p95_ms": float(np.quantile(w, 0.95)), "ulangan": ulangan}


def latensi_praproses(ulangan: int = 50) -> dict:
    """Biaya CLAHE dan letterbox pada citra berukuran khas dataset ini.

    Ukuran 2000 x 750 dipakai sebagai wakil: itu kira-kira ukuran medan citra
    AASCE yang khas. Angka ini bergantung ukuran citra masukan, berbeda dari
    latensi jaringan yang selalu bekerja pada kanvas tetap, jadi keduanya tidak
    boleh ditukar.
    """
    img = (np.random.default_rng(0).random((2000, 750)) * 255).astype(np.uint8)
    m = matriks_letterbox(750, 2000)
    for _ in range(5):
        warp(clahe(img), m)
    t0 = time.perf_counter()
    for _ in range(ulangan):
        warp(clahe(img), m)
    return {"rerata_ms": (time.perf_counter() - t0) / ulangan * 1000.0,
            "citra": "2000 x 750", "clahe_clip": CLAHE_CLIP,
            "clahe_petak": list(CLAHE_PETAK)}


def latensi_perambatan(n: int = T_CUPLIKAN, ulangan: int = 20) -> dict:
    """Biaya perambatan Monte Carlo per citra, dengan geometri tervektorisasi."""
    rng = np.random.default_rng(0)
    mu = np.zeros((68, 2))
    for i in range(17):
        for j, (dx, dy) in enumerate(((-50, -30), (50, -30), (-50, 30), (50, 30))):
            mu[i * 4 + j] = (190 + dx, 60 + 55.0 * i + dy)
    sd = np.full_like(mu, 3.0)
    satuan = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cuplik_sudut(mu, sd, satuan, 1024.0, n=n, rng=rng)
    t0 = time.perf_counter()
    for _ in range(ulangan):
        cuplik_sudut(mu, sd, satuan, 1024.0, n=n, rng=rng)
    return {"cuplikan": n,
            "rerata_ms": (time.perf_counter() - t0) / ulangan * 1000.0}


def ukur_semua(heteroskedastik: bool = True) -> dict:
    # pralatih=True bukan soal bobotnya di sini, melainkan soal jalur
    # forward-nya: bobot pra-latih mengaktifkan penormalan ImageNet di dalam
    # forward. Model yang diukur harus menjalankan operasi yang sama dengan
    # model yang akan dipasang, termasuk penormalan itu.
    model = JaringanLandmark(heteroskedastik=heteroskedastik, pralatih=True)
    hasil = {"mesin": {"prosesor": platform.processor(),
                       "sistem": platform.platform(),
                       "torch": torch.__version__},
             "masukan": [1, 1, TINGGI_KANVAS, LEBAR_KANVAS],
             "heteroskedastik": heteroskedastik,
             "parameter": jumlah_parameter(model)}
    hasil.update(flops_model(model))
    hasil["latensi_jaringan"] = [latensi_cpu(model, u) for u in UTAS]
    hasil["latensi_praproses"] = latensi_praproses()
    hasil["latensi_perambatan"] = latensi_perambatan()
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--titik-tunggal", action="store_true",
                    help="ukur varian T3 tanpa kepala ketidakpastian")
    a = ap.parse_args()

    h = ukur_semua(heteroskedastik=not a.titik_tunggal)
    print("parameter total   : %s" % format(h["parameter"]["total"], ","))
    print("FLOPs per citra   : %.3f G  (%s)" % (h["gflops"], h["konvensi"]))
    for l in h["latensi_jaringan"]:
        print("latensi %d utas    : %.2f +- %.2f ms (median %.2f, p95 %.2f)"
              % (l["utas"], l["rerata_ms"], l["sd_ms"], l["median_ms"],
                 l["p95_ms"]))
    print("praproses         : %.2f ms untuk citra %s"
          % (h["latensi_praproses"]["rerata_ms"], h["latensi_praproses"]["citra"]))
    print("perambatan MC     : %.2f ms untuk %d cuplikan"
          % (h["latensi_perambatan"]["rerata_ms"],
             h["latensi_perambatan"]["cuplikan"]))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(h, indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print("tersimpan:", a.json)


if __name__ == "__main__":
    main()
