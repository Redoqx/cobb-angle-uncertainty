"""T4 - kepala heteroskedastik: latih dengan NLL Gaussian, satu seed per jalan.

    python scripts/train_hetero.py --seed 0
    python scripts/train_hetero.py --seed 0 --epoch 3 --cepat   # uji asap

Resep, lipatan validasi, dan seluruh hiperparameter lain SENGAJA sama dengan
`scripts/train_baseline.py`. Yang berubah hanya dua hal: kepala mengeluarkan
log-varians, dan rugi berganti dari MSE menjadi NLL Gaussian setelah pemanasan.
Dengan begitu selisih T4 terhadap T3 dapat dibebankan pada kepala
ketidakpastian, bukan pada perbedaan resep.

Perbedaan penting lain terhadap T3: bobot model DISIMPAN. T5 (perambatan Monte
Carlo) dan T6 (kalibrasi conformal) memerlukan model yang sama persis, bukan
model yang dilatih ulang, karena set kalibrasi harus dinilai oleh model yang
kelak menilai set uji.

Keluaran per seed:
    results/t4/seed<N>.json   metrik dan diagnostik
    results/t4/seed<N>.pt     bobot terbaik menurut rugi validasi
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
from scipy.stats import spearmanr  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.data.dataset import DatasetCobb  # noqa: E402
from src.eval.metrics import mae_sudut, smape, sudut_dari_kanvas  # noqa: E402
from src.models.landmark_net import JaringanLandmark, jumlah_parameter  # noqa: E402
from src.models.losses import (LOG_VAR_MAKS, LOG_VAR_MIN,  # noqa: E402
                               rugi_heatmap, rugi_t4)
from scripts.train_baseline import (PORSI_VALIDASI, SEED_LIPATAN,  # noqa: E402
                                    SKALA, rakit, tinggi_citra)

HASIL = AKAR / "results" / "t4"


@torch.no_grad()
def kumpulkan(model, muat, perangkat) -> dict:
    """Jalankan model pada satu pemuat dan kumpulkan semua yang perlu dinilai.

    Galat landmark dan sudut dikembalikan dalam ruang PIKSEL ASLI; simpangan
    baku prediksi dalam ruang KANVAS. Simpangan baku sengaja tidak dipetakan
    ke piksel asli di sini karena faktor skalanya berbeda tiap citra; T5 yang
    menanganinya lewat pencuplikan.
    """
    model.eval()
    out = {"nama": [], "galat_px": [], "sigma": [], "galat_titik_px": [],
           "sudut_pred": [], "sudut_acuan": [], "gagal": [], "rugi": 0.0}
    n = 0
    for b in muat:
        citra = b["citra"].to(perangkat, non_blocking=True)
        target = b["titik"].to(perangkat, non_blocking=True)
        k = model(citra)
        out["rugi"] += nn.functional.mse_loss(
            k["titik"], target).item() * citra.shape[0]
        n += citra.shape[0]
        pred = k["titik"].cpu().numpy().astype(np.float64) * SKALA
        sig = (np.exp(0.5 * k["log_var"].cpu().numpy().astype(np.float64)) * SKALA
               if "log_var" in k else np.zeros_like(pred))
        for i, nama in enumerate(b["nama"]):
            balik = b["affine_balik"][i]
            pred_asli = T.terapkan_titik(balik, pred[i])
            d = np.linalg.norm(pred_asli - b["titik_asli"][i], axis=-1)
            out["nama"].append(nama)
            out["galat_px"].append(float(d.mean()))
            out["galat_titik_px"].append(d)                 # (68,)
            out["sigma"].append(sig[i])                     # (68,2) kanvas px
            try:
                out["sudut_pred"].append(
                    sudut_dari_kanvas(pred[i], balik, tinggi_citra(nama)))
                out["sudut_acuan"].append(b["sudut_acuan"][i])
            except Exception as e:                          # anotasi rusak
                out["gagal"].append("%s: %s" % (nama, e))
    out["rugi"] /= max(n, 1)
    return out


def diagnostik_varians(kum: dict) -> dict:
    """Apakah varians yang diprediksi benar-benar menunjuk galat?

    Dua korelasi peringkat Spearman, dan keduanya perlu:

    per_titik   atas seluruh 68 x N pasangan (sigma, galat) -- menangkap
                apakah model tahu landmark MANA yang sulit.
    per_citra   atas rerata tiap citra -- menangkap apakah model tahu CITRA
                mana yang sulit. Ini yang penting untuk penandaan klinis;
                korelasi per-titik bisa tinggi semata karena landmark ujung
                selalu lebih sulit daripada landmark tengah pada semua citra.
    """
    sig = np.stack(kum["sigma"])                       # (N,68,2)
    sig_titik = np.sqrt((sig ** 2).sum(axis=2) / 2.0)  # (N,68)
    galat = np.stack(kum["galat_titik_px"])            # (N,68)
    r_titik = spearmanr(sig_titik.ravel(), galat.ravel())
    r_citra = spearmanr(sig_titik.mean(axis=1), galat.mean(axis=1))
    return {"spearman_per_titik": float(r_titik.statistic),
            "p_per_titik": float(r_titik.pvalue),
            "spearman_per_citra": float(r_citra.statistic),
            "p_per_citra": float(r_citra.pvalue),
            "sigma_kanvas_rerata": float(sig_titik.mean()),
            "sigma_kanvas_min": float(sig_titik.min()),
            "sigma_kanvas_maks": float(sig_titik.max())}


def rugi_jalan(model, keluar: dict, target, bobot_nll: float, a) -> "torch.Tensor":
    """Rugi satu langkah, memilih bentuk yang sesuai dengan kepala yang dipakai.

    Kepala heatmap memakai entropi silang terhadap target Gaussian SELAMA
    pemanasan, bukan MSE koordinat: soft-argmax atas peta nyaris seragam
    memberi gradien praktis nol, dan pelatihan tidak bergerak (lihat
    `rugi_heatmap`). Sesudah pemanasan keduanya sama-sama memakai NLL atas
    koordinat, sehingga perbandingan antar kepala tetap pada besaran yang sama.
    """
    if a.kepala == "heatmap" and bobot_nll <= 0.0:
        return rugi_heatmap(keluar["peta"], target, model.log_suhu,
                            a.sigma_petak)
    return rugi_t4(keluar, target, bobot_nll, a.log_var_maks, a.log_var_min)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epoch", type=int, default=300)
    ap.add_argument("--sabar", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pekerja", type=int, default=4)
    ap.add_argument("--pemanasan", type=int, default=30,
                    help="epoch awal dengan rugi MSE sebelum NLL dinyalakan")
    ap.add_argument("--anotasi", choices=("asli", "terkurasi"), default="asli")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="pembanding MC dropout T8; mematikan kepala varians")
    ap.add_argument("--rugi", choices=("nll", "mse"), default="nll",
                    help="mse dipakai varian dropout, yang ketidakpastiannya "
                         "datang dari pencuplikan bobot, bukan dari kepala")
    ap.add_argument("--log-var-maks", type=float, default=LOG_VAR_MAKS,
                    dest="log_var_maks",
                    help="plafon jepitan log-varians di dalam rugi NLL. "
                         "Bawaan 4.0 berarti sigma <= 7,39 px kanvas, "
                         "padahal sigma yang diprediksi mencapai 581 px: di "
                         "atas plafon gradiennya nol sementara inferensi "
                         "memakai nilai mentah (temuan A5). Lebarkan ke 14 "
                         "untuk jalan pembanding yang plafonnya tak pernah "
                         "mengikat.")
    ap.add_argument("--log-var-min", type=float, default=LOG_VAR_MIN,
                    dest="log_var_min",
                    help="LANTAI jepitan log-varians. Inilah batas yang "
                         "benar-benar mengikat: -10 berarti sigma >= 6,90 px "
                         "kanvas, dan log_var dugaan berdesakan tepat di "
                         "atasnya (median -8,3 s.d. -9,6; 35,9% di bawah "
                         "lantai pada seed 0). Turunkan ke -20 untuk jalan "
                         "yang lantainya tidak pernah mengikat.")
    ap.add_argument("--kepala", choices=("global", "heatmap"), default="global",
                    help="heatmap: soft-argmax atas 68 peta panas, sigma dari "
                         "sebaran peta itu sendiri (temuan A6). Kepala global "
                         "memampatkan ke petak 8x3, yaitu 3,3 kali tinggi "
                         "satu vertebra.")
    ap.add_argument("--petak", type=int, nargs=2, default=(8, 3),
                    metavar=("TINGGI", "LEBAR"),
                    help="petak pooling kepala global")
    ap.add_argument("--sigma-petak", type=float, default=2.0,
                    dest="sigma_petak",
                    help="lebar target Gaussian kepala heatmap, dalam satuan "
                         "petak peta panas")
    ap.add_argument("--naik", type=int, default=4,
                    help="faktor naik-sampel kepala heatmap")
    ap.add_argument("--backbone", choices=("mobilenet_v3_small", "resnet50"),
                    default="mobilenet_v3_small",
                    help="resnet50 adalah jangkar akurasi berkapasitas besar "
                         "(temuan B7); resepnya identik, hanya backbone-nya "
                         "berganti")
    ap.add_argument("--split", type=str, default=None,
                    help="berkas pembagian alternatif, untuk uji daya tahan "
                         "split berulang (temuan A3). Bawaannya pembagian beku "
                         "configs/split.yaml.")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--cepat", action="store_true")
    a = ap.parse_args()

    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    sp = Path(a.split) if a.split else None
    latih_penuh = DatasetCobb("latih", anotasi=a.anotasi, augmentasi=True,
                              seed=a.seed, split=sp)
    latih_bersih = DatasetCobb("latih", anotasi=a.anotasi, augmentasi=False,
                               split=sp)
    uji = DatasetCobb("uji", anotasi=a.anotasi, augmentasi=False, split=sp)

    rng = np.random.default_rng(SEED_LIPATAN)
    urut = rng.permutation(len(latih_penuh))
    n_val = int(round(PORSI_VALIDASI * len(latih_penuh)))
    idx_val, idx_latih = urut[:n_val].tolist(), urut[n_val:].tolist()
    if sp is not None:                     # amandemen K1u: validasi berkelompok dari berkas lipatan
        import yaml
        dv = yaml.safe_load(sp.read_text())
        if "validasi" in dv:
            sv = set(dv["validasi"])
            idx_val = [i for i, n in enumerate(latih_penuh.nama) if n in sv]
            idx_latih = [i for i, n in enumerate(latih_penuh.nama) if n not in sv]
            assert len(idx_val) == len(sv)
    if a.cepat:
        idx_latih, idx_val = idx_latih[:16], idx_val[:8]

    muat_latih = DataLoader(Subset(latih_penuh, idx_latih), batch_size=a.batch,
                            shuffle=True, collate_fn=rakit,
                            num_workers=a.pekerja,
                            persistent_workers=a.pekerja > 0)
    muat_val = DataLoader(Subset(latih_bersih, idx_val), batch_size=a.batch,
                          shuffle=False, collate_fn=rakit, num_workers=a.pekerja,
                          persistent_workers=a.pekerja > 0)
    muat_uji = DataLoader(uji if not a.cepat else Subset(uji, list(range(8))),
                          batch_size=a.batch, shuffle=False, collate_fn=rakit,
                          num_workers=a.pekerja)

    # Varian MC dropout memakai kepala titik tunggal: ketidakpastiannya
    # berasal dari pencuplikan bobot saat inferensi, bukan dari keluaran
    # varians. Memakai keduanya sekaligus akan mencampur dua sumber dan
    # membuat pembandingnya tidak bisa ditafsirkan.
    hetero = a.rugi == "nll"
    model = JaringanLandmark(heteroskedastik=hetero, pralatih=True,
                             dropout=a.dropout, backbone=a.backbone,
                             petak=tuple(a.petak), kepala=a.kepala,
                             naik=a.naik).to(perangkat)
    par = jumlah_parameter(model)
    print("parameter: backbone %s | leher %s | kepala %s | TOTAL %s"
          % tuple(format(par[k], ",") for k in
                  ("backbone", "leher", "kepala", "total")))
    print("latih %d | validasi %d | uji %d | anotasi %s | perangkat %s"
          % (len(idx_latih), len(idx_val), len(muat_uji.dataset), a.anotasi,
             perangkat))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)

    # Penghentian dini memantau MSE validasi, BUKAN NLL validasi, supaya
    # perbandingannya dengan T3 setara: keduanya memilih epoch terbaik menurut
    # ukuran akurasi yang sama. NLL validasi tetap dicatat untuk penelusuran.
    terbaik, epoch_terbaik, bobot_terbaik = float("inf"), -1, None
    riwayat = []
    mulai = time.perf_counter()
    for epoch in range(a.epoch):
        model.train()
        bobot_nll = 0.0 if (epoch < a.pemanasan or not hetero) else 1.0
        jumlah, n = 0.0, 0
        for b in muat_latih:
            citra = b["citra"].to(perangkat, non_blocking=True)
            target = b["titik"].to(perangkat, non_blocking=True)
            rugi = rugi_jalan(model, model(citra), target, bobot_nll, a)
            opt.zero_grad(set_to_none=True)
            rugi.backward()
            opt.step()
            jumlah += rugi.item() * citra.shape[0]
            n += citra.shape[0]
        jadwal.step()

        model.eval()
        with torch.no_grad():
            v_mse, v_nll, m = 0.0, 0.0, 0
            for b in muat_val:
                citra = b["citra"].to(perangkat)
                target = b["titik"].to(perangkat)
                k = model(citra)
                v_mse += nn.functional.mse_loss(
                    k["titik"], target).item() * citra.shape[0]
                v_nll += rugi_jalan(model, k, target,
                                    1.0 if hetero else 0.0,
                                    a).item() * citra.shape[0]
                m += citra.shape[0]
            v_mse, v_nll = v_mse / max(m, 1), v_nll / max(m, 1)
        riwayat.append({"epoch": epoch, "latih": jumlah / max(n, 1),
                        "val_mse": v_mse, "val_nll": v_nll,
                        "nll_aktif": bobot_nll > 0})

        # Epoch pemanasan tidak boleh ikut dipilih: bobotnya belum pernah
        # dilatih dengan NLL, jadi kepala varians masih berada di nilai awal.
        if (epoch >= a.pemanasan or not hetero) and v_mse < terbaik - 1e-9:
            terbaik, epoch_terbaik = v_mse, epoch
            bobot_terbaik = {k: v.detach().clone()
                             for k, v in model.state_dict().items()}
        if epoch_terbaik >= 0 and epoch - epoch_terbaik >= a.sabar:
            print("berhenti dini pada epoch %d (terbaik %d)"
                  % (epoch, epoch_terbaik))
            break
        if epoch % 10 == 0 or epoch == a.epoch - 1:
            print("epoch %3d  latih %.6f  val_mse %.6f  val_nll %.6f  %s"
                  % (epoch, jumlah / max(n, 1), v_mse, v_nll,
                     "NLL" if bobot_nll else "pemanasan"))

    durasi = time.perf_counter() - mulai
    if bobot_terbaik is not None:
        model.load_state_dict(bobot_terbaik)

    kum = kumpulkan(model, muat_uji, perangkat)
    p = np.stack(kum["sudut_pred"])
    acuan = np.stack(kum["sudut_acuan"])
    hasil = {"seed": a.seed, "anotasi": a.anotasi,
             "galat_landmark_px": float(np.mean(kum["galat_px"])),
             "smape": smape(p, acuan),
             "epoch_terbaik": epoch_terbaik, "pemanasan": a.pemanasan,
             "rugi_validasi_terbaik": terbaik, "detik": durasi,
             "parameter": par, "gagal": kum["gagal"]}
    hasil.update(mae_sudut(p, acuan))
    hasil["dropout"] = a.dropout
    hasil["rugi"] = a.rugi
    hasil["log_var_maks"] = a.log_var_maks
    hasil["split"] = a.split or "configs/split.yaml"
    hasil["backbone"] = a.backbone
    hasil["kepala"] = a.kepala
    hasil["petak"] = list(a.petak)
    hasil["log_var_min"] = a.log_var_min
    hasil["sigma_plafon_kanvas_px"] = float(np.exp(0.5 * a.log_var_maks))
    if hetero:
        hasil.update(diagnostik_varians(kum))

    print()
    kunci = ["galat_landmark_px", "mae_utama", "mae_atas", "mae_bawah",
             "mae_gabungan", "smape"]
    if hetero:
        kunci += ["spearman_per_titik", "spearman_per_citra",
                  "sigma_kanvas_rerata"]
    for k in kunci:
        print("  %-22s %.4f" % (k, hasil[k]))

    if not a.cepat:
        HASIL.mkdir(parents=True, exist_ok=True)
        nama = ("%s-seed%d" % (a.tag, a.seed)) if a.tag else ("seed%d" % a.seed)
        (HASIL / (nama + ".json")).write_text(
            json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
        torch.save({"state_dict": model.state_dict(), "seed": a.seed,
                    "anotasi": a.anotasi, "epoch_terbaik": epoch_terbaik,
                    "heteroskedastik": hetero, "dropout": a.dropout,
                    "backbone": a.backbone, "kepala": a.kepala,
                    "petak": list(a.petak), "naik": a.naik},
                   HASIL / (nama + ".pt"))
        (HASIL / (nama + "-riwayat.json")).write_text(
            json.dumps(riwayat, indent=1), encoding="utf-8")
        print("\ntersimpan:", HASIL / (nama + ".json"), "dan .pt")


if __name__ == "__main__":
    main()
