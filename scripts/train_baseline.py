"""T3 — model dasar titik tunggal: latih dan evaluasi, satu seed per jalan.

    python scripts/train_baseline.py --seed 0
    python scripts/train_baseline.py --seed 0 --epoch 3 --cepat   # uji asap

Keluaran per seed disimpan sebagai JSON di results/t3/seed<N>.json, lalu
`scripts/ringkas_t3.py` merangkum kelimanya menjadi rerata plus-minus simpangan
baku.

Resep pelatihan mengikuti docs/status-dan-rencana.md Bagian 4.2: AdamW laju awal
3e-4 dengan peluruhan kosinus, batch 8, maksimum 300 epoch, penghentian dini
setelah 40 epoch tanpa perbaikan.

Lipatan validasi untuk penghentian dini diambil dari 331 citra latih dengan
seed TETAP, bukan seed eksperimen, sehingga kelima jalan berlatih pada data yang
persis sama dan ragam antar-jalan murni berasal dari inisialisasi serta urutan
data. Set kalibrasi TIDAK boleh dipakai di sini: ia disisihkan untuk conformal
dan menyentuhnya akan merusak jaminan cakupan.

Rugi yang dipakai MSE, bukan L1. Alasannya keterbandingan: NLL Gaussian pada T4
dengan varians tetap menyusut persis menjadi MSE, sehingga selisih T3 dan T4
murni berasal dari kepala ketidakpastian, bukan dari penggantian fungsi rugi.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy dan torch

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import cv2  # noqa: E402
from src.data.dataset import DIR_CITRA, DatasetCobb  # noqa: E402
from src.data.transforms import LEBAR_KANVAS, TINGGI_KANVAS  # noqa: E402
from src.eval.metrics import (galat_landmark, mae_sudut,  # noqa: E402
                              smape, sudut_dari_kanvas)
from src.models.landmark_net import JaringanLandmark, jumlah_parameter  # noqa: E402

SEED_LIPATAN = 20260928      # tetap; menentukan lipatan validasi, bukan model
PORSI_VALIDASI = 0.10
HASIL = AKAR / "results" / "t3"

SKALA = np.array([LEBAR_KANVAS, TINGGI_KANVAS], dtype=np.float64)


def rakit(butir: list[dict]) -> dict:
    """Satukan butir dataset menjadi batch; bagian non-tensor tetap list."""
    return {
        "citra": torch.from_numpy(np.stack([b["citra"] for b in butir])),
        "titik": torch.from_numpy(
            np.stack([b["titik"] / SKALA for b in butir])).float(),
        "titik_asli": [b["titik_asli"] for b in butir],
        "affine_balik": [b["affine_balik"] for b in butir],
        "sudut_acuan": np.stack([b["sudut_acuan"] for b in butir]),
        "nama": [b["nama"] for b in butir],
    }


def tinggi_citra(nama: str) -> int:
    return cv2.imread(str(DIR_CITRA / nama), cv2.IMREAD_GRAYSCALE).shape[0]


@torch.no_grad()
def evaluasi(model, muat, perangkat, hitung_sudut: bool = True) -> dict:
    model.eval()
    rugi_total, n = 0.0, 0
    galat_px, sudut_pred, sudut_acuan, gagal = [], [], [], []
    for b in muat:
        citra = b["citra"].to(perangkat, non_blocking=True)
        target = b["titik"].to(perangkat, non_blocking=True)
        keluar = model(citra)["titik"]
        rugi_total += nn.functional.mse_loss(keluar, target).item() * citra.shape[0]
        n += citra.shape[0]
        if not hitung_sudut:
            continue
        pred = keluar.cpu().numpy().astype(np.float64) * SKALA
        for i, nama in enumerate(b["nama"]):
            asli = b["affine_balik"][i]
            from src.data import transforms as T
            galat_px.append(galat_landmark(T.terapkan_titik(asli, pred[i]),
                                           b["titik_asli"][i]))
            try:
                sudut_pred.append(sudut_dari_kanvas(pred[i], asli,
                                                    tinggi_citra(nama)))
                sudut_acuan.append(b["sudut_acuan"][i])
            except Exception as e:                      # anotasi rusak, dicatat
                gagal.append("%s: %s" % (nama, e))
    hasil = {"rugi": rugi_total / max(n, 1)}
    if hitung_sudut and sudut_pred:
        p = np.stack(sudut_pred)
        a = np.stack(sudut_acuan)
        hasil.update(mae_sudut(p, a))
        hasil["smape"] = smape(p, a)
        hasil["galat_landmark_px"] = float(np.mean(galat_px))
        hasil["gagal"] = gagal
    return hasil


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epoch", type=int, default=300)
    ap.add_argument("--sabar", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pekerja", type=int, default=4)
    ap.add_argument("--kanal", type=int, default=128,
                    help="lebar kanal leher kepala (bawaan 128)")
    ap.add_argument("--petak", type=int, nargs=2, default=[8, 3],
                    help="ukuran pooling adaptif kepala (bawaan 8 3)")
    ap.add_argument("--tag", type=str, default="",
                    help="awalan nama berkas hasil, untuk ablasi")
    ap.add_argument("--cepat", action="store_true",
                    help="uji asap: potong data dan lewati penyimpanan")
    a = ap.parse_args()

    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    latih_penuh = DatasetCobb("latih", anotasi="asli", augmentasi=True, seed=a.seed)
    latih_bersih = DatasetCobb("latih", anotasi="asli", augmentasi=False)
    uji = DatasetCobb("uji", anotasi="asli", augmentasi=False)

    # Lipatan validasi deterministik, sama untuk semua seed.
    rng = np.random.default_rng(SEED_LIPATAN)
    urut = rng.permutation(len(latih_penuh))
    n_val = int(round(PORSI_VALIDASI * len(latih_penuh)))
    idx_val, idx_latih = urut[:n_val].tolist(), urut[n_val:].tolist()
    if a.cepat:
        idx_latih, idx_val = idx_latih[:16], idx_val[:8]

    muat_latih = DataLoader(Subset(latih_penuh, idx_latih), batch_size=a.batch,
                            shuffle=True, collate_fn=rakit,
                            num_workers=a.pekerja, drop_last=False,
                            persistent_workers=a.pekerja > 0)
    muat_val = DataLoader(Subset(latih_bersih, idx_val), batch_size=a.batch,
                          shuffle=False, collate_fn=rakit, num_workers=a.pekerja,
                          persistent_workers=a.pekerja > 0)
    muat_uji = DataLoader(uji if not a.cepat else Subset(uji, list(range(8))),
                          batch_size=a.batch, shuffle=False, collate_fn=rakit,
                          num_workers=a.pekerja)

    model = JaringanLandmark(heteroskedastik=False, pralatih=True,
                             kanal_antara=a.kanal,
                             petak=tuple(a.petak)).to(perangkat)
    par = jumlah_parameter(model)
    print("parameter: backbone %s | leher %s | kepala %s | TOTAL %s"
          % tuple(format(par[k], ",") for k in
                  ("backbone", "leher", "kepala", "total")))
    print("latih %d | validasi %d | uji %d | perangkat %s"
          % (len(idx_latih), len(idx_val), len(muat_uji.dataset), perangkat))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)

    terbaik, epoch_terbaik, bobot_terbaik = float("inf"), -1, None
    mulai = time.perf_counter()
    for epoch in range(a.epoch):
        model.train()
        jumlah, n = 0.0, 0
        for b in muat_latih:
            citra = b["citra"].to(perangkat, non_blocking=True)
            target = b["titik"].to(perangkat, non_blocking=True)
            rugi = nn.functional.mse_loss(model(citra)["titik"], target)
            opt.zero_grad(set_to_none=True)
            rugi.backward()
            opt.step()
            jumlah += rugi.item() * citra.shape[0]
            n += citra.shape[0]
        jadwal.step()

        val = evaluasi(model, muat_val, perangkat, hitung_sudut=False)["rugi"]
        if val < terbaik - 1e-9:
            terbaik, epoch_terbaik = val, epoch
            bobot_terbaik = {k: v.detach().clone()
                             for k, v in model.state_dict().items()}
        if epoch - epoch_terbaik >= a.sabar:
            print("berhenti dini pada epoch %d (terbaik %d)" % (epoch, epoch_terbaik))
            break
        if epoch % 10 == 0 or epoch == a.epoch - 1:
            print("epoch %3d  latih %.6f  validasi %.6f  terbaik %.6f (ep %d)"
                  % (epoch, jumlah / max(n, 1), val, terbaik, epoch_terbaik))

    durasi = time.perf_counter() - mulai
    if bobot_terbaik is not None:
        model.load_state_dict(bobot_terbaik)

    hasil = evaluasi(model, muat_uji, perangkat, hitung_sudut=True)
    hasil.update({"seed": a.seed, "kanal": a.kanal, "petak": list(a.petak),
                  "epoch_terbaik": epoch_terbaik,
                  "rugi_validasi_terbaik": terbaik, "detik": durasi,
                  "parameter": par})
    print()
    for k in ("galat_landmark_px", "mae_utama", "mae_atas", "mae_bawah",
              "mae_gabungan", "smape"):
        if k in hasil:
            print("  %-20s %.4f" % (k, hasil[k]))
    if hasil.get("gagal"):
        print("  citra gagal dihitung sudutnya: %d" % len(hasil["gagal"]))

    if not a.cepat:
        HASIL.mkdir(parents=True, exist_ok=True)
        # Tag menjadi AWALAN, bukan akhiran: scripts/ringkas_t3.py memungut
        # berkas dengan glob "seed*.json", sehingga hasil ablasi yang bernama
        # "seed0-...json" akan ikut terhitung sebagai jalan utama dan merusak
        # rerata lima seed.
        nama_berkas = ("%s-seed%d.json" % (a.tag, a.seed)) if a.tag             else ("seed%d.json" % a.seed)
        berkas = HASIL / nama_berkas
        berkas.write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print("\ntersimpan:", berkas)


if __name__ == "__main__":
    main()
