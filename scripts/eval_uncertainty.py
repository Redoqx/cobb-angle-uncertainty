"""T5 + T6 + T7 - rambatkan ketidakpastian, kalibrasi, lalu nilai seluruhnya.

    python scripts/eval_uncertainty.py --seed 0
    python scripts/eval_uncertainty.py --seed 0 --cuplikan 50 --cepat

Satu jalan skrip ini memakai SATU model T4 yang sudah tersimpan, lalu:

  1. menjalankannya pada set KALIBRASI dan set UJI;
  2. merambatkan ketidakpastian landmark menjadi sebaran sudut lewat Monte
     Carlo (T5, K8: T = 1000 cuplikan, geometri tervektorisasi);
  3. mengkalibrasi lebar interval dengan split conformal pada set kalibrasi,
     lalu menerapkannya pada set uji (T6, K11: 90% dan 95%);
  4. menghitung seluruh metrik T7: cakupan, lebar, galat kalibrasi, korelasi
     peringkat, metrik subset dekat-ambang, dan simulasi pembacaan klinis.

Urutannya tidak boleh dibalik. Kuantil conformal HARUS ditarik dari set
kalibrasi yang belum pernah disentuh model, lalu dipakai apa adanya pada set
uji. Menarik kuantil dari set uji akan menghasilkan cakupan yang kelihatan
sempurna dan tidak berarti apa pun.

Keluaran: results/t5t7/seed<N>.json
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
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.data.dataset import DatasetCobb  # noqa: E402
from src.eval import uq  # noqa: E402
from src.eval.metrics import mae_sudut, smape, sudut_dari_kanvas  # noqa: E402
from src.geometry.cobb import cobb_angles  # noqa: E402
from src.models.landmark_net import JaringanLandmark  # noqa: E402
from src.uncertainty.conformal import (ConformalSudut,  # noqa: E402
                                       cakupan_serentak,
                                       galat_baku_cakupan, mpiw, picp)
from src.uncertainty.propagate import (T_CUPLIKAN, cuplik_sudut,  # noqa: E402
                                       ringkas_cuplikan)
from scripts.train_baseline import SKALA, rakit, tinggi_citra  # noqa: E402

HASIL = AKAR / "results" / "t5t7"
CABANG_KODE = {"C": 0, "S-atas": 1, "S-bawah": 2}


def nyalakan_dropout(model) -> None:
    """Aktifkan HANYA lapis dropout, sisanya tetap mode evaluasi.

    `model.train()` juga akan menghidupkan pembaruan statistik BatchNorm dan
    memakai statistik batch alih-alih statistik berjalan. Itu mengubah
    prediksi karena alasan yang sama sekali tidak berhubungan dengan
    ketidakpastian, dan dengan batch 8 citra efeknya besar. Jadi dropout
    dinyalakan satu per satu.
    """
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


@torch.no_grad()
def prediksi(model_list, citra, sumber: str, k_cuplikan: int):
    """(mu, sigma) ternormalisasi kanvas, dari salah satu dari tiga sumber.

    hetero    satu model, satu jalan: sigma langsung dari kepala log-varians.
    dropout   satu model, k jalan dengan dropout hidup: sigma = simpangan baku
              antar-jalan. Ini ketidakpastian EPISTEMIK saja; derau anotasi
              tidak masuk, jadi wajar bila lebih sempit.
    ensemble  m model: sigma^2 = rerata varians anggota + varians rerata
              anggota, yaitu pemisahan baku aleatorik dan epistemik.
    """
    if sumber == "hetero":
        k = model_list[0](citra)
        return k["titik"], torch.exp(0.5 * k["log_var"])
    if sumber == "dropout":
        nyalakan_dropout(model_list[0])
        jalan = torch.stack([model_list[0](citra)["titik"]
                             for _ in range(k_cuplikan)])
        return jalan.mean(0), jalan.std(0, unbiased=True)
    if sumber == "ensemble":
        mu, var = [], []
        for m in model_list:
            k = m(citra)
            mu.append(k["titik"])
            var.append(torch.exp(k["log_var"]) if "log_var" in k
                       else torch.zeros_like(k["titik"]))
        mu = torch.stack(mu)
        var = torch.stack(var)
        return mu.mean(0), torch.sqrt(var.mean(0) + mu.var(0, unbiased=True))
    raise ValueError(sumber)


@torch.no_grad()
def jalankan(model_list, bagian: str, perangkat, pekerja: int,
             batas: int | None = None, sumber: str = "hetero",
             k_cuplikan: int = 50, anotasi: str = "asli",
             split: Path | None = None) -> dict:
    """Prediksi model pada satu bagian split, lengkap dengan yang perlu diolah."""
    ds = DatasetCobb(bagian, anotasi=anotasi, augmentasi=False, split=split)
    if batas:
        ds = Subset(ds, list(range(batas)))
    muat = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=rakit,
                      num_workers=pekerja)
    out = {k: [] for k in ("nama", "mu", "sigma", "balik", "tinggi",
                           "galat_px", "sudut_pred", "sudut_acuan", "cabang")}
    for b in muat:
        t_mu, t_sg = prediksi(model_list, b["citra"].to(perangkat), sumber,
                              k_cuplikan)
        mu = t_mu.cpu().numpy().astype(np.float64) * SKALA
        sg = t_sg.cpu().numpy().astype(np.float64) * SKALA
        for i, nama in enumerate(b["nama"]):
            balik = b["affine_balik"][i]
            tinggi = float(tinggi_citra(nama))
            pred_asli = T.terapkan_titik(balik, mu[i])
            r = cobb_angles(pred_asli, tinggi)
            out["nama"].append(nama)
            out["mu"].append(mu[i])
            out["sigma"].append(sg[i])
            out["balik"].append(balik)
            out["tinggi"].append(tinggi)
            out["galat_px"].append(float(np.linalg.norm(
                pred_asli - b["titik_asli"][i], axis=-1).mean()))
            out["sudut_pred"].append([r["main"], r["upper"], r["lower"]])
            out["cabang"].append(CABANG_KODE[r["branch"]])
            out["sudut_acuan"].append(b["sudut_acuan"][i])
    for k in ("sudut_pred", "sudut_acuan"):
        out[k] = np.array(out[k], np.float64)
    return out


def rambatkan(bagian: dict, n_cuplikan: int, seed: int) -> dict:
    """Monte Carlo per citra; kembalikan sd sudut dan diagnostik pelompatan."""
    rng = np.random.default_rng(seed)
    sd, frac_beda = [], []
    lebar_mentah, batas_mentah = {90: [], 95: []}, {90: [], 95: []}
    for i in range(len(bagian["nama"])):
        cuplikan, cabang = cuplik_sudut(bagian["mu"][i], bagian["sigma"][i],
                                        bagian["balik"][i],
                                        bagian["tinggi"][i], n=n_cuplikan,
                                        rng=rng)
        r = ringkas_cuplikan(cuplikan, cabang,
                             cabang_titik=bagian["cabang"][i])
        sd.append(r["sd"])
        frac_beda.append(r["frac_cabang_beda"])
        for t in (90, 95):
            lebar_mentah[t].append(r["kuantil_%d" % t]["lebar"])
            batas_mentah[t].append((r["kuantil_%d" % t]["bawah"],
                                    r["kuantil_%d" % t]["atas"]))
    return {"sd": np.array(sd, np.float64),
            "frac_cabang_beda": np.array(frac_beda, np.float64),
            "lebar_mentah": {t: np.array(v, np.float64)
                             for t, v in lebar_mentah.items()},
            # batas kuantil MC MENTAH, belum terkalibrasi. Disimpan supaya
            # cakupan pra-conformal dapat dihitung di sini dan tidak lagi
            # bergantung pada skrip sekali pakai (utang perkakas T15).
            "batas_mentah": {t: np.array(v, np.float64)
                             for t, v in batas_mentah.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bobot", type=Path, nargs="+", default=None,
                    help="bawaan results/t4/seed<N>.pt; untuk ensemble beri "
                         "beberapa berkas")
    ap.add_argument("--sumber", choices=("hetero", "dropout", "ensemble"),
                    default="hetero")
    ap.add_argument("--k", type=int, default=50,
                    help="banyak jalan stokastik untuk MC dropout")
    ap.add_argument("--anotasi", choices=("asli", "terkurasi"), default="asli")
    ap.add_argument("--cuplikan", type=int, default=T_CUPLIKAN)
    ap.add_argument("--pekerja", type=int, default=4)
    ap.add_argument("--split", type=str, default=None,
                    help="berkas pembagian alternatif; harus SAMA dengan yang "
                         "dipakai melatih bobotnya (temuan A3)")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--cepat", action="store_true")
    a = ap.parse_args()

    # RNG torch HARUS dibenihi di sini, bukan hanya di pelatihan. MC dropout
    # menarik 50 jalan stokastik lewat RNG global torch; tanpa benih ini,
    # menjalankan ulang eval yang persis sama memberi angka yang berbeda. Yang
    # terukur sebelum benih ini ada: rho sudut utama bergeser sampai 0,076 dan
    # MPIW95 sampai 5,0 antar dua jalan yang seharusnya identik -- sebesar
    # efek yang sedang diukur. Lengan hetero dan ensemble tidak terpengaruh
    # (keduanya tidak menarik dari RNG torch saat eval) dan tetap bit-identik.
    torch.manual_seed(a.seed)

    daftar = a.bobot or [AKAR / "results" / "t4" / ("seed%d.pt" % a.seed)]
    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_list = []
    for b in daftar:
        if not Path(b).exists():
            raise SystemExit("bobot tidak ada: %s" % b)
        simpanan = torch.load(b, map_location=perangkat, weights_only=True)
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
        model_list.append(m)
    if a.sumber == "dropout" and model_list[0].dropout <= 0:
        raise SystemExit("bobot ini dilatih tanpa dropout; MC dropout mustahil")
    if a.sumber == "ensemble" and len(model_list) < 2:
        raise SystemExit("ensemble butuh lebih dari satu bobot")

    batas = 16 if a.cepat else None
    sp = Path(a.split) if a.split else None
    kal = jalankan(model_list, "kalibrasi", perangkat, a.pekerja, batas,
                   a.sumber, a.k, a.anotasi, sp)
    uji = jalankan(model_list, "uji", perangkat, a.pekerja, batas,
                   a.sumber, a.k, a.anotasi, sp)
    print("kalibrasi %d | uji %d | cuplikan %d | sumber %s (%d bobot)"
          % (len(kal["nama"]), len(uji["nama"]), a.cuplikan, a.sumber,
             len(model_list)))

    mc_kal = rambatkan(kal, a.cuplikan, a.seed)
    mc_uji = rambatkan(uji, a.cuplikan, a.seed + 1000)

    hasil = {"seed": a.seed, "bobot": [str(b) for b in daftar],
             "sumber": a.sumber, "k_dropout": a.k, "anotasi": a.anotasi,
             "cuplikan": a.cuplikan,
             "n_kalibrasi": len(kal["nama"]), "n_uji": len(uji["nama"]),
             "galat_landmark_px": float(np.mean(uji["galat_px"])),
             "smape": smape(uji["sudut_pred"], uji["sudut_acuan"])}
    hasil.update(mae_sudut(uji["sudut_pred"], uji["sudut_acuan"]))

    # --- T5: apakah sebaran sudut melebar di tempat yang semestinya? -------
    galat_uji = np.abs(uji["sudut_pred"] - uji["sudut_acuan"])
    hasil["mc"] = {
        "sd_rerata": mc_uji["sd"].mean(axis=0).tolist(),
        "sd_median": np.median(mc_uji["sd"], axis=0).tolist(),
        "sd_maks": mc_uji["sd"].max(axis=0).tolist(),
        "frac_cabang_beda_rerata": float(mc_uji["frac_cabang_beda"].mean()),
        "n_citra_cabang_goyah": int((mc_uji["frac_cabang_beda"] > 0.05).sum()),
        "lebar_mentah_90": mc_uji["lebar_mentah"][90].mean(axis=0).tolist(),
        "lebar_mentah_95": mc_uji["lebar_mentah"][95].mean(axis=0).tolist()}

    # Cakupan interval kuantil MC MENTAH, yakni sebelum penyesuaian conformal.
    # Ia BUKAN interval 90% atau 95% yang boleh dilaporkan sebagai hasil; ia
    # dicatat justru untuk menunjukkan ke arah mana sebaran mentah salah, yang
    # menopang butir batasan kovarians diagonal di Diskusi. Sebelumnya angka
    # ini hanya ada di skrip sekali pakai.
    # Dua interval mentah yang BERBEDA dicatat, dan tidak boleh dipertukarkan:
    #   kuantil_*  kuantil empiris langsung atas T cuplikan MC;
    #   z_*        interval Gauss +- z * u_m di sekitar dugaan titik, yakni
    #              bentuk yang DIKUTIP Section Metode ("the raw +- z u_m
    #              interval covers 0.836 of the main angles ...").
    # Keduanya menjawab pertanyaan yang sama secara kasar -- apakah sebaran
    # mentah terlalu sempit -- tetapi angkanya tidak sama, dan yang dikutip
    # naskah adalah yang kedua.
    Z = {90: 1.6448536269514722, 95: 1.959963984540054}
    for t in (90, 95):
        lo = mc_uji["batas_mentah"][t][:, 0, :]
        hi = mc_uji["batas_mentah"][t][:, 1, :]
        hasil["mc"]["picp_kuantil_mentah_%d" % t] = picp(uji["sudut_acuan"],
                                                         lo, hi).tolist()
        hasil["mc"]["cakupan_serentak_kuantil_mentah_%d" % t] = cakupan_serentak(
            uji["sudut_acuan"], lo, hi)
        zlo = uji["sudut_pred"] - Z[t] * mc_uji["sd"]
        zhi = uji["sudut_pred"] + Z[t] * mc_uji["sd"]
        hasil["mc"]["picp_z_mentah_%d" % t] = picp(uji["sudut_acuan"],
                                                   zlo, zhi).tolist()
        hasil["mc"]["cakupan_serentak_z_mentah_%d" % t] = cakupan_serentak(
            uji["sudut_acuan"], zlo, zhi)

    # Korelasi peringkat: sd dugaan vs galat sebenarnya. Dihitung untuk sudut
    # utama dan untuk rerata ketiga sudut; keduanya dilaporkan karena sudut
    # utama yang dipakai keputusan klinis, sementara rerata yang mewakili
    # kualitas ketidakpastian secara keseluruhan.
    hasil["korelasi"] = {
        "sudut_utama": uq.korelasi_peringkat(mc_uji["sd"][:, 0],
                                             galat_uji[:, 0]),
        "rerata_tiga_sudut": uq.korelasi_peringkat(mc_uji["sd"].mean(axis=1),
                                                   galat_uji.mean(axis=1)),
        "sd_vs_galat_landmark": uq.korelasi_peringkat(
            mc_uji["sd"].mean(axis=1), np.array(uji["galat_px"]))}

    # --- T6: kalibrasi conformal ------------------------------------------
    hasil["conformal"] = {}
    interval = {}
    for tingkat in (90, 95):
        alpha = 1.0 - tingkat / 100.0
        blok = {}
        for mode, ternorm in (("ternormalisasi", True), ("mutlak", False)):
            c = ConformalSudut(alpha, ternormalisasi=ternorm)
            c.fit(kal["sudut_acuan"], kal["sudut_pred"],
                  mc_kal["sd"] if ternorm else None)
            lo, hi = c.interval(uji["sudut_pred"],
                               mc_uji["sd"] if ternorm else None)
            blok[mode] = {
                "q": c.q.tolist(),
                "picp": picp(uji["sudut_acuan"], lo, hi).tolist(),
                "mpiw": mpiw(lo, hi).tolist(),
                "cakupan_serentak": cakupan_serentak(uji["sudut_acuan"], lo, hi),
                "galat_baku_cakupan": galat_baku_cakupan(len(uji["nama"]), alpha)}
            if ternorm:
                interval[tingkat] = (lo, hi)
        hasil["conformal"]["tingkat_%d" % tingkat] = blok

    hasil["kalibrasi"] = uq.kurva_kalibrasi(
        kal["sudut_acuan"], kal["sudut_pred"], mc_kal["sd"],
        uji["sudut_acuan"], uji["sudut_pred"], mc_uji["sd"])
    hasil["kalibrasi_mutlak"] = uq.kurva_kalibrasi(
        kal["sudut_acuan"], kal["sudut_pred"], mc_kal["sd"],
        uji["sudut_acuan"], uji["sudut_pred"], mc_uji["sd"],
        ternormalisasi=False)

    # --- T7: subset dekat-ambang dan simulasi pembacaan klinis ------------
    masker = uq.subset_dekat_ambang(uji["sudut_acuan"][:, 0])
    lo95, hi95 = interval[95]
    hasil["subset"] = {
        nama: uq.metrik_subset(uji["sudut_acuan"], uji["sudut_pred"],
                               mc_uji["sd"].mean(axis=1), lo95, hi95, m)
        for nama, m in masker.items()}
    hasil["pembacaan_klinis"] = {
        "tingkat_%d" % t: uq.tertangkap_oleh_interval(
            uji["sudut_acuan"][:, 0], interval[t][0][:, 0],
            interval[t][1][:, 0], uji["sudut_pred"][:, 0])
        for t in (90, 95)}

    # Data per citra disimpan utuh. Alasannya bukan kelengkapan demi
    # kelengkapan: gambar-gambar naskah (diagram keandalan, sebar sd-galat)
    # harus dapat digambar ulang tanpa menjalankan model lagi, dan angka di
    # naskah harus dapat dilacak ke citra yang mana.
    hasil["per_citra"] = {
        "nama": uji["nama"],
        "sudut_acuan": uji["sudut_acuan"].tolist(),
        "sudut_pred": uji["sudut_pred"].tolist(),
        "sd_mc": mc_uji["sd"].tolist(),
        "galat_px": [float(v) for v in uji["galat_px"]],
        "frac_cabang_beda": mc_uji["frac_cabang_beda"].tolist(),
        "bawah_95": lo95.tolist(), "atas_95": hi95.tolist(),
        "bawah_90": interval[90][0].tolist(),
        "atas_90": interval[90][1].tolist()}

    # Daftar citra paling tidak pasti, untuk ditelusuri manusia dan dipakai
    # sebagai gambar di naskah. Bukan metrik; alat pemeriksaan.
    urut = np.argsort(-mc_uji["sd"][:, 0])
    hasil["paling_tak_pasti"] = [
        {"nama": uji["nama"][i], "sd_utama": float(mc_uji["sd"][i, 0]),
         "galat_utama": float(galat_uji[i, 0]),
         "acuan_utama": float(uji["sudut_acuan"][i, 0]),
         "frac_cabang_beda": float(mc_uji["frac_cabang_beda"][i])}
        for i in urut[:5].tolist()]

    print()
    print("MAE gabungan        %.3f deg | SMAPE %.2f"
          % (hasil["mae_gabungan"], hasil["smape"]))
    print("sd MC sudut utama   %.3f deg (median %.3f, maks %.3f)"
          % (hasil["mc"]["sd_rerata"][0], hasil["mc"]["sd_median"][0],
             hasil["mc"]["sd_maks"][0]))
    print("cabang goyah        %d citra (>5%% cuplikan pindah cabang)"
          % hasil["mc"]["n_citra_cabang_goyah"])
    print("Spearman sd-galat   utama %.3f | rerata-tiga %.3f"
          % (hasil["korelasi"]["sudut_utama"]["spearman"],
             hasil["korelasi"]["rerata_tiga_sudut"]["spearman"]))
    for t in (90, 95):
        b = hasil["conformal"]["tingkat_%d" % t]
        print("conformal %d%%: ternorm PICP %s lebar %s | mutlak PICP %s lebar %s"
              % (t,
                 np.round(b["ternormalisasi"]["picp"], 3),
                 np.round(b["ternormalisasi"]["mpiw"], 2),
                 np.round(b["mutlak"]["picp"], 3),
                 np.round(b["mutlak"]["mpiw"], 2)))
    print("galat kalibrasi     ternorm %.4f | mutlak %.4f"
          % (hasil["kalibrasi"]["galat_kalibrasi"],
             hasil["kalibrasi_mutlak"]["galat_kalibrasi"]))

    if not a.cepat:
        HASIL.mkdir(parents=True, exist_ok=True)
        nama = ("%s-seed%d" % (a.tag, a.seed)) if a.tag else ("seed%d" % a.seed)
        berkas = HASIL / (nama + ".json")
        berkas.write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print("\ntersimpan:", berkas)


if __name__ == "__main__":
    main()
