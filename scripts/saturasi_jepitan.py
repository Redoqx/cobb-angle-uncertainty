"""Fraksi koordinat yang menumbuk jepitan log-varians, per bobot -- T2 dan T9.

    python scripts/saturasi_jepitan.py
    python scripts/saturasi_jepitan.py --pola "results/t4/m-kurasi-seed*.pt"

Mengapa ini perlu berskrip. `src/models/losses.py` menjepit `log_var` ke
[LOG_VAR_MIN, LOG_VAR_MAKS]. Sejak T9 ditulis ulang, fraksi koordinat yang
duduk DI BAWAH LANTAI bukan lagi catatan pinggir: ia salah satu dari dua
penjelasan saingan atas urutan rho antar-lengan, dan naskah harus menyebut
keduanya. Angka yang menopang klaim tidak boleh berasal dari skrip sekali
pakai, jadi angkanya dibangkitkan di sini dan ditulis ke JSON.

Yang diukur. Untuk setiap bobot hetero yang dapat dimuat, seluruh keluaran
`log_var` atas SET UJI dikumpulkan (17 landmark x 2 sumbu x n citra), lalu
dilaporkan fraksi yang < LOG_VAR_MIN dan yang > LOG_VAR_MAKS. Perhatikan
bahwa nilai keluaran kepala sudah terjepit; yang dihitung di sini adalah
keluaran kepala SEBELUM penjepitan rugi, yaitu `log_var` mentah jaringan, jadi
fraksi ini mengukur seberapa sering jepitan itu benar-benar mengikat.

Bobot dibaca konfigurasinya sendiri (`petak`, `backbone`, `kepala`,
`anotasi`, `dropout`) dari checkpoint, sebab lengan pilot A6 memakai tulang
belakang dan petak kepala yang berbeda. Bobot yang arsitekturnya tidak dapat
direkonstruksi DILEWATI dan dicatat, bukan ditebak.

Bobot titik tunggal (dropout, garis dasar) tidak punya kepala log-varians dan
karena itu tidak muncul di sini sama sekali -- justru itu yang membuat kedua
lengan tersebut berguna sebagai kontrol bebas-jepitan di T9.

Keluaran: results/saturasi-jepitan.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import src.runtime  # noqa: E402,F401
from src.data.dataset import DatasetCobb  # noqa: E402
from src.models.landmark_net import JaringanLandmark  # noqa: E402
from src.models.losses import LOG_VAR_MAKS, LOG_VAR_MIN  # noqa: E402
from scripts.train_baseline import rakit  # noqa: E402

POLA_BAWAAN = ("results/t4/seed*.pt", "results/t4/dasar-seed*.pt",
               "results/t4/plafon-seed*.pt", "results/t4/p-resnet-seed*.pt",
               "results/t4/kurasi-seed*.pt", "results/t4/m-kurasi-seed*.pt",
               "results/t4/ulang*.pt")


def kumpulkan_log_var(bobot: Path, dev, cache: dict) -> dict:
    sp = torch.load(bobot, map_location=dev, weights_only=True)
    anotasi = sp.get("anotasi", "asli")
    try:
        model = JaringanLandmark(
            heteroskedastik=True, pralatih=True,
            dropout=float(sp.get("dropout", 0.0)),
            petak=tuple(sp.get("petak", (8, 3))),
            backbone=sp.get("backbone", "mobilenet_v3_small"),
            kepala=sp.get("kepala", "global")).to(dev)
        model.load_state_dict(sp["state_dict"])
    except Exception as e:  # arsitektur tak dapat direkonstruksi: catat, jangan tebak
        return {"nama": bobot.name, "dilewati": str(e)[:160]}
    model.eval()
    if anotasi not in cache:
        ds = DatasetCobb("uji", anotasi=anotasi, augmentasi=False)
        cache[anotasi] = DataLoader(ds, batch_size=8, shuffle=False,
                                    collate_fn=rakit, num_workers=2)
    nilai = []
    with torch.no_grad():
        for batch in cache[anotasi]:
            nilai.append(model(batch["citra"].to(dev))["log_var"]
                         .cpu().numpy().ravel())
    lv = np.concatenate(nilai)
    return {"nama": bobot.name, "anotasi": anotasi, "n_koordinat": int(lv.size),
            "log_var_min": float(lv.min()), "log_var_maks": float(lv.max()),
            "log_var_median": float(np.median(lv)),
            "frac_bawah_lantai": float((lv < LOG_VAR_MIN).mean()),
            "frac_atas_plafon": float((lv > LOG_VAR_MAKS).mean())}


def lengan_dari(nama: str) -> str:
    batang = nama[:-3] if nama.endswith(".pt") else nama
    if batang.startswith("seed"):
        return "seed"
    if "-seed" in batang:
        return batang.rsplit("-seed", 1)[0]
    return batang.rstrip("0123456789") or batang


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pola", nargs="+", default=list(POLA_BAWAAN))
    ap.add_argument("--json", type=Path,
                    default=AKAR / "results/saturasi-jepitan.json")
    arg = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("jepitan rugi: log_var dalam [%.1f, %.1f] -> sigma ternorm "
          "[%.6f, %.4f]" % (LOG_VAR_MIN, LOG_VAR_MAKS,
                            float(np.exp(0.5 * LOG_VAR_MIN)),
                            float(np.exp(0.5 * LOG_VAR_MAKS))))

    berkas = sorted({Path(p) for pola in arg.pola
                     for p in glob.glob(str(AKAR / pola))})
    if not berkas:
        sys.exit("tidak ada bobot yang cocok dengan pola: %s" % arg.pola)

    cache: dict = {}
    baris, dilewati = [], []
    for b in berkas:
        r = kumpulkan_log_var(b, dev, cache)
        if "dilewati" in r:
            dilewati.append(r)
            print("%-30s DILEWATI (%s)" % (r["nama"], r["dilewati"][:60]))
            continue
        baris.append(r)
        print("%-30s anot=%-10s n=%6d  log_var [%7.2f,%7.2f] median %6.2f | "
              "bawah lantai %5.1f%%  atas plafon %4.1f%%"
              % (r["nama"], r["anotasi"], r["n_koordinat"], r["log_var_min"],
                 r["log_var_maks"], r["log_var_median"],
                 100 * r["frac_bawah_lantai"], 100 * r["frac_atas_plafon"]))

    per_lengan: dict = {}
    for r in baris:
        per_lengan.setdefault(lengan_dari(r["nama"]), []).append(r)
    print("\n=== rerata per lengan ===")
    ringkas = {}
    for lengan, rs in sorted(per_lengan.items()):
        f = np.array([x["frac_bawah_lantai"] for x in rs])
        p = np.array([x["frac_atas_plafon"] for x in rs])
        ringkas[lengan] = {
            "n_bobot": len(rs),
            "frac_bawah_lantai_rerata": float(f.mean()),
            "frac_bawah_lantai_min": float(f.min()),
            "frac_bawah_lantai_maks": float(f.max()),
            "frac_atas_plafon_rerata": float(p.mean())}
        print("  %-12s n=%2d  bawah lantai rerata %5.1f%% (rentang %4.1f-%5.1f%%)"
              "  atas plafon rerata %4.1f%%"
              % (lengan, len(rs), 100 * f.mean(), 100 * f.min(), 100 * f.max(),
                 100 * p.mean()))

    arg.json.parent.mkdir(parents=True, exist_ok=True)
    arg.json.write_text(json.dumps(
        {"log_var_min": LOG_VAR_MIN, "log_var_maks": LOG_VAR_MAKS,
         "per_bobot": baris, "per_lengan": ringkas, "dilewati": dilewati},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("\ntertulis: %s" % arg.json)


if __name__ == "__main__":
    main()
