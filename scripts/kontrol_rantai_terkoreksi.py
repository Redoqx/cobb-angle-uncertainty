"""Dekomposisi rantai yang DIPERBAIKI -- temuan A2, A4, dan A9 tinjauan 1 Nov 2026.

    python scripts/kontrol_rantai_terkoreksi.py
    python scripts/kontrol_rantai_terkoreksi.py --tag plafon   # jalan A5

`scripts/kontrol_rantai.py` yang lama salah menempatkan mata rantainya, dan
tinjauan sejawat menunjukkan datanya sendiri membuktikan itu. Tiga kekeliruan
yang diperbaiki di sini:

**A2 -- yang disebut "mata rantai pertama" bukan mata rantai pertama.**
Skrip lama memakai `sd_mc`, yaitu simpangan baku sudut SESUDAH perambatan
Monte Carlo, lalu menyebut korelasinya terhadap galat landmark sebagai
sambungan "varians landmark -> galat landmark". Padahal sambungan pertama
yang sesungguhnya memakai sigma landmark LANGSUNG dari kepala, sebelum
perambatan apa pun menyentuhnya.

**A4 -- sambungan terakhir nyaris dijamin null oleh konstruksinya.**
Skrip lama memakai `galat_px`, rerata galat atas 68 landmark, sebagai
prediktor galat sudut. Tetapi sudut utama hanya bergantung pada DUA vertebra
yang dipilih argmax, yaitu 8 landmark. Rerata atas 68 titik memang tidak akan
memeringkat galat sudut; itu hampir tautologi, bukan sifat definisi Cobb.
Skrip ini mengukur tiga prediktor berdampingan:

    galat_px        rerata atas 68 landmark          (yang dipakai naskah)
    galat_ujung     rerata atas 8 landmark vertebra ujung TERPILIH
    galat_kemiringan  selisih sudut vektor kemiringan kedua vertebra itu

Vertebra ujung diambil dari `apex` hasil `cobb_angles` pada landmark ACUAN,
bukan pada prediksi: yang ditanya adalah "seberapa akurat model pada vertebra
yang MEMANG menentukan sudut", sehingga acuannya harus menentukan mana itu.

**A9 -- narasi "cabang" diandaikan, tidak dibuktikan.**
`frac_cabang_beda` diuji terhadap galat ketiga sudut. Kalau ia tidak
berhubungan, ketidakstabilan cabang tetap fakta menarik tentang definisinya
tetapi bukan penjelasan galat yang diamati, dan narasi itu harus dicabut.

Tambahan yang diminta A2: sd_MC dan galat sudut diuji terhadap KEPARAHAN
(sudut acuan). Kalau sd_MC berkorelasi negatif dengan keparahan sementara
galat berkorelasi positif, maka rho ~ 0 bukan "tidak informatif" melainkan
dua efek nyata yang saling meniadakan -- mekanisme yang berbeda, dan lebih
kuat, daripada yang tertulis di naskah.

Catatan satuan. sigma keluar dalam piksel KANVAS, sedangkan galat landmark
dihitung dalam piksel ASLI. Untuk korelasi peringkat ANTAR citra, kedua
satuan itu tidak sebanding karena faktor skala tiap citra berbeda. Keduanya
dilaporkan: `sigma_kanvas` apa adanya, dan `sigma_asli` setelah dikalikan
faktor skala affine balik tiap citra.

Keluaran: results/kontrol-rantai-terkoreksi[-tag].json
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
from scipy.stats import spearmanr  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.data.dataset import DatasetCobb  # noqa: E402
from src.geometry.cobb import cobb_angles  # noqa: E402
from src.models.landmark_net import JaringanLandmark  # noqa: E402
from scripts.train_baseline import SKALA, rakit, tinggi_citra  # noqa: E402

T4 = AKAR / "results" / "t4"
T5T7 = AKAR / "results" / "t5t7"
HASIL = AKAR / "results"


def skala_balik(balik: np.ndarray) -> float:
    """Faktor skala linear affine balik: akar dari |determinan| bagian 2x2."""
    a = np.asarray(balik, np.float64)[:, :2]
    return float(np.sqrt(abs(np.linalg.det(a))))


@torch.no_grad()
def kumpulkan(model, perangkat, pekerja: int, anotasi: str) -> dict:
    """Jalankan satu model pada set uji; kembalikan semua per citra."""
    ds = DatasetCobb("uji", anotasi=anotasi, augmentasi=False)
    muat = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=rakit,
                      num_workers=pekerja)
    out: dict[str, list] = {k: [] for k in (
        "nama", "galat_px", "galat_ujung", "galat_kemiringan",
        "sigma_kanvas_68", "sigma_kanvas_8", "sigma_asli_68", "sigma_asli_8",
        "sudut_pred", "sudut_acuan", "apex")}
    for b in muat:
        k = model(b["citra"].to(perangkat))
        mu = k["titik"].cpu().numpy().astype(np.float64) * SKALA
        sg = (torch.exp(0.5 * k["log_var"]).cpu().numpy().astype(np.float64)
              * SKALA)
        for i, nama in enumerate(b["nama"]):
            balik = b["affine_balik"][i]
            tinggi = float(tinggi_citra(nama))
            pred = T.terapkan_titik(balik, mu[i])          # (68,2) px asli
            acuan = np.asarray(b["titik_asli"][i], np.float64)
            r_acuan = cobb_angles(acuan, tinggi)
            r_pred = cobb_angles(pred, tinggi)

            # Vertebra ujung yang MEMANG menentukan sudut utama, menurut acuan.
            v_atas, v_bawah = r_acuan["apex"]
            idx = np.concatenate([np.arange(4 * v_atas, 4 * v_atas + 4),
                                  np.arange(4 * v_bawah, 4 * v_bawah + 4)])

            jarak = np.linalg.norm(pred - acuan, axis=-1)   # (68,)
            out["galat_px"].append(float(jarak.mean()))
            out["galat_ujung"].append(float(jarak[idx].mean()))

            # Galat arah kemiringan: sudut antara vektor kiri->kanan prediksi
            # dan acuan, untuk kedua vertebra ujung, dirata-ratakan. Inilah
            # besaran yang benar-benar masuk ke rumus sudut Cobb.
            galat_arah = []
            for v in (v_atas, v_bawah):
                q_p = pred[4 * v:4 * v + 4]
                q_a = acuan[4 * v:4 * v + 4]
                vp = (q_p[1] + q_p[3]) / 2 - (q_p[0] + q_p[2]) / 2
                va = (q_a[1] + q_a[3]) / 2 - (q_a[0] + q_a[2]) / 2
                kos = float(np.clip(
                    vp @ va / (np.linalg.norm(vp) * np.linalg.norm(va)
                               + 1e-12), -1.0, 1.0))
                galat_arah.append(np.degrees(np.arccos(kos)))
            out["galat_kemiringan"].append(float(np.mean(galat_arah)))

            s = skala_balik(balik)
            sig = np.linalg.norm(sg[i], axis=-1)            # (68,) kanvas px
            out["sigma_kanvas_68"].append(float(sig.mean()))
            out["sigma_kanvas_8"].append(float(sig[idx].mean()))
            out["sigma_asli_68"].append(float(sig.mean() * s))
            out["sigma_asli_8"].append(float(sig[idx].mean() * s))

            out["nama"].append(nama)
            out["apex"].append([int(v_atas), int(v_bawah)])
            out["sudut_pred"].append([r_pred["main"], r_pred["upper"],
                                      r_pred["lower"]])
            out["sudut_acuan"].append(list(b["sudut_acuan"][i]))
    return out


def rho(x, y) -> tuple[float, float]:
    r = spearmanr(np.asarray(x, np.float64), np.asarray(y, np.float64))
    return float(r.statistic), float(r.pvalue)


def ringkas(v: list[float]) -> dict:
    a = np.asarray(v, np.float64)
    return {"rerata": float(a.mean()),
            "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "per_seed": [float(x) for x in a]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", type=str, default="",
                    help="awalan nama bobot di results/t4, mis. 'plafon'")
    ap.add_argument("--seed", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--anotasi", choices=("asli", "terkurasi"), default="asli")
    ap.add_argument("--pekerja", type=int, default=4)
    a = ap.parse_args()

    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre = (a.tag + "-") if a.tag else ""

    # Kumpulkan per seed -------------------------------------------------
    per_seed = {}
    for s in a.seed:
        bobot = T4 / ("%sseed%d.pt" % (pre, s))
        if not bobot.exists():
            print("lewati, bobot tidak ada:", bobot)
            continue
        simpanan = torch.load(bobot, map_location=perangkat, weights_only=True)
        m = JaringanLandmark(
            heteroskedastik=simpanan.get("heteroskedastik", True),
            pralatih=True, dropout=simpanan.get("dropout", 0.0),
            backbone=simpanan.get("backbone", "mobilenet_v3_small"),
            petak=tuple(simpanan.get("petak", (8, 3))),
            kepala=simpanan.get("kepala", "global"),
            naik=simpanan.get("naik", 4),
            ).to(perangkat)
        m.load_state_dict(simpanan["state_dict"])
        m.eval()
        per_seed[s] = kumpulkan(m, perangkat, a.pekerja, a.anotasi)
        print("seed %d: %d citra uji" % (s, len(per_seed[s]["nama"])))
    if not per_seed:
        raise SystemExit("tidak ada bobot yang bisa dibaca")

    # sd_MC dan frac_cabang_beda diambil dari t5t7 (hasil perambatan) ------
    t5t7 = {}
    for s in a.seed:
        f = T5T7 / ("%sseed%d.json" % (pre, s))
        if f.exists():
            t5t7[s] = json.loads(f.read_text(encoding="utf-8"))["per_citra"]

    hasil: dict = {"tag": a.tag or "bawaan", "anotasi": a.anotasi,
                   "seed": sorted(per_seed), "n_uji_per_seed":
                   len(next(iter(per_seed.values()))["nama"])}

    # ---- A2 sambungan pertama yang sesungguhnya ----
    kum: dict[str, list] = {k: [] for k in (
        "sigma68_galat68", "sigma8_galat8", "sigma68_galat68_asli",
        "sigma8_galat8_asli", "galat68_sudut", "galat8_sudut",
        "kemiringan_sudut", "sigma8_sudut")}
    for s, d in per_seed.items():
        gs = np.abs(np.array(d["sudut_pred"]) - np.array(d["sudut_acuan"]))[:, 0]
        kum["sigma68_galat68"].append(rho(d["sigma_kanvas_68"], d["galat_px"])[0])
        kum["sigma8_galat8"].append(rho(d["sigma_kanvas_8"], d["galat_ujung"])[0])
        kum["sigma68_galat68_asli"].append(
            rho(d["sigma_asli_68"], d["galat_px"])[0])
        kum["sigma8_galat8_asli"].append(
            rho(d["sigma_asli_8"], d["galat_ujung"])[0])
        kum["galat68_sudut"].append(rho(d["galat_px"], gs)[0])
        kum["galat8_sudut"].append(rho(d["galat_ujung"], gs)[0])
        kum["kemiringan_sudut"].append(rho(d["galat_kemiringan"], gs)[0])
        kum["sigma8_sudut"].append(rho(d["sigma_kanvas_8"], gs)[0])
    hasil["sambungan"] = {k: ringkas(v) for k, v in kum.items()}

    # ---- A2 keparahan: digabung atas seluruh pasangan citra-seed ----
    if t5t7:
        sd_all, galat_all, acuan_all, cabang_all, galat3_all = [], [], [], [], []
        for s, pc in t5t7.items():
            sd_all += [r[0] for r in pc["sd_mc"]]
            ga = np.abs(np.array(pc["sudut_pred"]) - np.array(pc["sudut_acuan"]))
            galat_all += list(ga[:, 0])
            galat3_all.append(ga)
            acuan_all += [r[0] for r in pc["sudut_acuan"]]
            cabang_all += list(pc["frac_cabang_beda"])
        r1, p1 = rho(sd_all, acuan_all)
        r2, p2 = rho(galat_all, acuan_all)
        hasil["keparahan"] = {
            "n_pasangan": len(sd_all),
            "sd_mc_vs_sudut_acuan": {"rho": r1, "p": p1},
            "galat_sudut_vs_sudut_acuan": {"rho": r2, "p": p2},
            "catatan": ("n ini adalah pasangan citra-seed, BUKAN n efektif. "
                        "Citra uji yang sama dipakai ulang tiap seed, jadi "
                        "p di sini optimistis -- lihat temuan A3."),
        }
        # ---- A9 cabang ----
        g3 = np.concatenate(galat3_all, axis=0)
        hasil["cabang"] = {
            nama: dict(zip(("rho", "p"), rho(cabang_all, g3[:, i])))
            for i, nama in enumerate(("utama", "atas", "bawah"))}

    HASIL.mkdir(parents=True, exist_ok=True)
    nama = "kontrol-rantai-terkoreksi%s.json" % (("-" + a.tag) if a.tag else "")
    (HASIL / nama).write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- cetak ----
    print("\n== Sambungan rantai, rho Spearman, rerata %d seed (n = %d per seed)"
          % (len(per_seed), hasil["n_uji_per_seed"]))
    label = {
        "sigma68_galat68": "sigma(68) -> galat(68)        [mata rantai 1 SEBENARNYA]",
        "sigma8_galat8":   "sigma(8)  -> galat(8) ujung",
        "galat68_sudut":   "galat(68) -> galat sudut      [yang dipakai naskah]",
        "galat8_sudut":    "galat(8)  -> galat sudut      [A4: kontrol yang benar]",
        "kemiringan_sudut": "galat kemiringan -> galat sudut [A4: paling langsung]",
        "sigma8_sudut":    "sigma(8)  -> galat sudut",
    }
    for k, teks in label.items():
        r = hasil["sambungan"][k]
        print("   %-46s %+.3f +- %.3f" % (teks, r["rerata"], r["sd"]))
    if "keparahan" in hasil:
        print("\n== Keparahan (digabung %d pasangan citra-seed)"
              % hasil["keparahan"]["n_pasangan"])
        for k in ("sd_mc_vs_sudut_acuan", "galat_sudut_vs_sudut_acuan"):
            v = hasil["keparahan"][k]
            print("   %-34s rho = %+.3f  p = %.2g" % (k, v["rho"], v["p"]))
        print("\n== A9 frac_cabang_beda -> galat sudut")
        for k, v in hasil["cabang"].items():
            print("   %-10s rho = %+.3f  p = %.2g" % (k, v["rho"], v["p"]))
    print("\ntersimpan:", HASIL / nama)


if __name__ == "__main__":
    main()
