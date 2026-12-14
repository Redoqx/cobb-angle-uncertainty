"""Gambar kualitatif: satu citra pasti dan satu citra tidak pasti, berdampingan.

    python scripts/figures_kualitatif.py --seed 0

Memilih dua citra uji dari `results/t5t7/seed<N>.json`: yang simpangan baku
sudut utamanya PALING BESAR dan yang PALING KECIL. Keduanya digambar dengan
landmark acuan dan landmark prediksi ter-overlay, berikut histogram sebaran
sudut utama dari cuplikan Monte Carlo.

Gunanya satu: memperlihatkan bahwa lebar interval yang dilaporkan model bukan
angka abstrak. Pada citra yang tidak pasti, sebaran sudutnya memang melebar,
dan kalau pelompatan cabang terjadi, histogramnya tampak bermodus dua. Butir
"contoh kualitatif: satu citra dengan sebaran sudut bimodal" pada
`docs/KEBUTUHAN-SECTION.md` dijawab gambar ini.

Label bahasa Inggris, karena gambar yang sama dipakai kedua versi naskah.
Nama berkas citra TIDAK dicetak di gambar: citra radiograf pasien tidak
diredistribusikan, dan penanda per berkas memudahkan pelacakan balik.

Keluaran: results/figur/kualitatif.png dan .pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy dan torch

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.data.dataset import DIR_CITRA, DatasetCobb  # noqa: E402
from src.models.landmark_net import JaringanLandmark  # noqa: E402
from src.uncertainty.propagate import T_CUPLIKAN, cuplik_sudut  # noqa: E402

HASIL = AKAR / "results" / "t5t7"
KELUAR = AKAR / "results" / "figur"
SKALA = None   # diisi di main dari ukuran kanvas


def muat_model(seed: int, perangkat):
    bobot = AKAR / "results" / "t4" / ("seed%d.pt" % seed)
    simpanan = torch.load(bobot, map_location=perangkat, weights_only=True)
    # Arsitektur direkonstruksi dari simpanan, bukan diandaikan: sejak
    # temuan A6 ada pilihan kepala dan backbone, dan bobot lama tanpa kunci
    # itu tetap termuat sebagai konfigurasi bawaan.
    model = JaringanLandmark(
        heteroskedastik=True, pralatih=True,
        backbone=simpanan.get("backbone", "mobilenet_v3_small"),
        petak=tuple(simpanan.get("petak", (8, 3))),
        kepala=simpanan.get("kepala", "global"),
        naik=simpanan.get("naik", 4)).to(perangkat)
    model.load_state_dict(simpanan["state_dict"])
    return model.eval()


def siapkan(nama: str, model, perangkat, cuplikan: int, seed: int) -> dict:
    """Jalankan model pada satu citra bernama dan kumpulkan semuanya."""
    ds = DatasetCobb("uji", anotasi="asli", augmentasi=False)
    i = ds.nama.index(nama)
    butir = ds[i]
    with torch.no_grad():
        k = model(torch.from_numpy(butir["citra"])[None].to(perangkat))
    skala = np.array([butir["citra"].shape[2], butir["citra"].shape[1]],
                     np.float64)
    mu = k["titik"][0].cpu().numpy().astype(np.float64) * skala
    sg = np.exp(0.5 * k["log_var"][0].cpu().numpy().astype(np.float64)) * skala
    citra = cv2.imread(str(DIR_CITRA / nama), cv2.IMREAD_GRAYSCALE)
    cuplik, cabang = cuplik_sudut(mu, sg, butir["affine_balik"],
                                 float(citra.shape[0]), n=cuplikan,
                                 rng=np.random.default_rng(seed))
    return {"citra": citra, "acuan": butir["titik_asli"],
            "pred": T.terapkan_titik(butir["affine_balik"], mu),
            "cuplikan": cuplik, "cabang": cabang,
            "sudut_acuan": butir["sudut_acuan"]}


def gambar(kolom: list[tuple[str, dict]]) -> None:
    fig, sumbu = plt.subplots(2, len(kolom), figsize=(4.4 * len(kolom), 7.6),
                              gridspec_kw={"height_ratios": [2.6, 1.0]})
    for j, (judul, d) in enumerate(kolom):
        atas, bawah = sumbu[0, j], sumbu[1, j]
        atas.imshow(d["citra"], cmap="gray")
        atas.scatter(d["acuan"][:, 0], d["acuan"][:, 1], s=5, c="limegreen",
                     label="reference landmarks")
        atas.scatter(d["pred"][:, 0], d["pred"][:, 1], s=5, c="orangered",
                     marker="x", label="predicted landmarks")
        atas.set_title(judul, fontsize=9)
        atas.axis("off")
        if j == 0:
            atas.legend(fontsize=7, loc="lower right", framealpha=0.8)

        utama = d["cuplikan"][:, 0]
        bawah.hist(utama, bins=40, color="steelblue", edgecolor="white")
        bawah.axvline(d["sudut_acuan"][0], color="limegreen", lw=1.6,
                      label="reference %.1f$^\\circ$" % d["sudut_acuan"][0])
        bawah.axvline(utama.mean(), color="orangered", ls="--", lw=1.4,
                      label="MC mean %.1f$^\\circ$" % utama.mean())
        bawah.set_xlabel("main Cobb angle over %d MC samples (deg)"
                         % utama.size)
        bawah.set_ylabel("samples")
        bawah.legend(fontsize=7)
        bawah.grid(alpha=0.3, axis="y")
        bawah.set_title("s.d. %.2f$^\\circ$, %.0f%% of samples switch branch"
                        % (utama.std(ddof=1),
                           100.0 * (d["cabang"] != d["cabang"][0]).mean()),
                        fontsize=8)
    KELUAR.mkdir(parents=True, exist_ok=True)
    for sufiks in (".png", ".pdf"):
        fig.savefig(KELUAR / ("kualitatif" + sufiks), dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print("tersimpan: results/figur/kualitatif.png dan .pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cuplikan", type=int, default=T_CUPLIKAN)
    a = ap.parse_args()

    berkas = HASIL / ("seed%d.json" % a.seed)
    if not berkas.exists():
        raise SystemExit("belum ada %s; jalankan eval_uncertainty.py" % berkas)
    d = json.loads(berkas.read_text(encoding="utf-8"))
    sd = np.array(d["per_citra"]["sd_mc"])[:, 0]
    nama = d["per_citra"]["nama"]
    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = muat_model(a.seed, perangkat)

    i_tinggi = int(np.argmax(sd))
    print("paling tidak pasti : %s (sd %.2f deg)" % (nama[i_tinggi],
                                                     sd[i_tinggi]))

    # Citra "paling pasti" TIDAK boleh diambil begitu saja dari sd terkecil.
    # Definisi resmi menjepit kosinus ke [0,1], sehingga sudut tidak pernah
    # melampaui 90 derajat. Pada kurva sangat berat, cuplikan menumpuk di
    # langit-langit itu dan sd-nya mengecil justru karena terpotong, bukan
    # karena modelnya yakin. Citra seperti itu akan menyesatkan sebagai contoh
    # "pasti", jadi dilewati - dan kejadiannya sendiri dilaporkan, karena
    # langit-langit 90 derajat itu temuan tersendiri.
    i_rendah, dilewati = None, []
    for i in np.argsort(sd):
        kandidat = siapkan(nama[int(i)], model, perangkat, a.cuplikan,
                           a.seed + 1)
        jenuh = float((kandidat["cuplikan"][:, 0] >= 89.5).mean())
        if jenuh > 0.05:
            dilewati.append((nama[int(i)], sd[int(i)], jenuh))
            continue
        i_rendah, d_rendah = int(i), kandidat
        break
    if i_rendah is None:
        raise SystemExit("semua citra uji menumpuk di langit-langit 90 derajat")
    for n, s, j in dilewati:
        print("dilewati (jenuh 90 deg, %.0f%% cuplikan): %s (sd %.2f)"
              % (100 * j, n, s))
    print("paling pasti       : %s (sd %.2f deg)" % (nama[i_rendah],
                                                     sd[i_rendah]))

    kolom = [
        ("(a) most uncertain test image", siapkan(nama[i_tinggi], model,
                                                  perangkat, a.cuplikan,
                                                  a.seed)),
        ("(b) most certain test image\n(images saturating the 90$^\\circ$ "
         "ceiling excluded)", d_rendah)]
    gambar(kolom)


if __name__ == "__main__":
    main()
