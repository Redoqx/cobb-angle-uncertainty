"""E1 persiapan -- cache mu dan sigma landmark per citra, kalibrasi dan uji.

    conda run -n skoliosis python -I scripts/e1_cache_prediksi.py            # semua lengan
    conda run -n skoliosis python -I scripts/e1_cache_prediksi.py --lengan dasar

E1 (penskalaan sigma terkendali, review/protokol_eksperimen_lanjutan_*.md
Bagian 5) butuh prediksi landmark yang TETAP sementara skala sigma diubah.
Skrip ini menjalankan inferensi saja, tanpa pelatihan, dengan fungsi
`prediksi` dan `jalankan` dari scripts/eval_uncertainty.py apa adanya, jadi
mu, sigma, affine balik, dan tinggi citra identik dengan jalur yang
menghasilkan results/t5t7/*.json.

Pemeriksaan bawaan: sudut titik yang dihitung dari cache harus sama dengan
`per_citra.sudut_pred` di JSON lengan yang sama. Kalau tidak, skrip berhenti.

Keluaran: results/e1-cache/<lengan>-seed<N>.npz (diabaikan git; bangkitkan
ulang dengan skrip ini). TIDAK menyimpan landmark acuan -- AASCE tidak
diredistribusikan -- hanya sudut acuan, yang sudah ada di JSON hasil.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy dan torch

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.models.landmark_net import JaringanLandmark  # noqa: E402
from scripts.eval_uncertainty import jalankan  # noqa: E402

T4 = AKAR / "results" / "t4"
T5 = AKAR / "results" / "t5t7"
KELUAR = AKAR / "results" / "e1-cache"

# lengan -> (sumber, daftar bobot per seed, nama JSON pembanding per seed)
def resep(lengan: str, seed: int):
    if lengan in ("dasar", "plafon", "p-resnet"):
        return "hetero", [T4 / ("%s-seed%d.pt" % (lengan, seed))], \
            T5 / ("%s-seed%d.json" % (lengan, seed))
    if lengan == "m-dropout":
        return "dropout", [T4 / ("m-dropout-seed%d.pt" % seed)], \
            T5 / ("m-dropout-seed%d.json" % seed)
    if lengan == "m-ensemble":
        # Anggota tetap dasar-seed1..4; kelima "seed" hanya berbeda benih MC.
        return "ensemble", [T4 / ("dasar-seed%d.pt" % s) for s in (1, 2, 3, 4)], \
            T5 / ("m-ensemble-seed%d.json" % seed)
    raise ValueError(lengan)


def muat_model(berkas, perangkat):
    out = []
    for b in berkas:
        s = torch.load(b, map_location=perangkat, weights_only=True)
        m = JaringanLandmark(
            heteroskedastik=s.get("heteroskedastik", True), pralatih=True,
            dropout=s.get("dropout", 0.0),
            backbone=s.get("backbone", "mobilenet_v3_small"),
            petak=tuple(s.get("petak", (8, 3))), kepala=s.get("kepala", "global"),
            naik=s.get("naik", 4)).to(perangkat)
        m.load_state_dict(s["state_dict"])
        m.eval()
        out.append(m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lengan", nargs="+",
                    default=["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"])
    ap.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=50, help="jalan MC dropout")
    ap.add_argument("--pekerja", type=int, default=4)
    a = ap.parse_args()

    KELUAR.mkdir(parents=True, exist_ok=True)
    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for lengan in a.lengan:
        for seed in a.seed:
            sumber, bobot, json_acuan = resep(lengan, seed)
            # Sama dengan eval_uncertainty.py: benih torch = seed, supaya jalan
            # MC dropout identik dengan yang menghasilkan JSON-nya.
            torch.manual_seed(seed)
            model = muat_model(bobot, perangkat)
            simpan = {}
            for bagian in ("kalibrasi", "uji"):
                r = jalankan(model, bagian, perangkat, a.pekerja,
                             sumber=sumber, k_cuplikan=a.k)
                for kunci in ("mu", "sigma", "balik", "tinggi", "sudut_pred",
                              "sudut_acuan", "cabang", "galat_px"):
                    simpan["%s_%s" % (bagian, kunci)] = np.asarray(r[kunci])
                simpan["%s_nama" % bagian] = np.asarray(r["nama"])

            # Pemeriksaan: sudut titik dari cache = JSON naskah.
            ref = json.loads(json_acuan.read_text())["per_citra"]
            beda_nama = list(ref["nama"]) != list(simpan["uji_nama"])
            selisih = float(np.abs(np.asarray(ref["sudut_pred"])
                                   - simpan["uji_sudut_pred"]).max())
            status = "COCOK" if (not beda_nama and selisih < 1e-6) else "BEDA"
            np.savez_compressed(KELUAR / ("%s-seed%d.npz" % (lengan, seed)),
                                sumber=sumber, **simpan)
            print("%-10s seed %d  %-8s  kal %d uji %d  selisih sudut vs JSON %.2e  %s"
                  % (lengan, seed, sumber, len(simpan["kalibrasi_nama"]),
                     len(simpan["uji_nama"]), selisih, status), flush=True)
            if status != "COCOK":
                raise SystemExit("cache %s-seed%d tidak mereproduksi JSON-nya"
                                 % (lengan, seed))


if __name__ == "__main__":
    main()
