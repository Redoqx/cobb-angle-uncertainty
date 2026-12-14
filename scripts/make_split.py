"""Bekukan pembagian data ke configs/split.yaml  (tahapan T1).

Pembagian ditarik SATU KALI lalu dibekukan. Sesudah berkas ini ada, jangan
menjalankan ulang skrip dengan parameter berbeda: angka hasil eksperimen tidak
lagi sebanding kalau pembagiannya bergeser. Skrip ini deterministik, jadi
menjalankannya ulang dengan parameter yang sama menghasilkan berkas identik.

    python scripts/make_split.py            # tulis configs/split.yaml
    python scripts/make_split.py --check     # verifikasi berkas yang sudah ada

Keputusan yang diwujudkan (lihat docs/status-dan-rencana.md Bagian 4):

  K1  Himpunan citra     : seluruh 481 citra. Tiga citra yang anotasi
                           terkurasinya memuat < 17 vertebra hanya dikecualikan
                           pada run yang berlatih memakai anotasi terkurasi,
                           karena format 68 titik tidak dapat mewakilinya.
                           428 citra `Suitable for training = 1` dicatat
                           terpisah sebagai uji sensitivitas.
  K2  Sudut acuan > 90   : tiga citra tetap boleh dilatih, tetapi DIKELUARKAN
                           dari set uji, sebab sudut acuannya tidak mungkin
                           dihasilkan kode evaluasi resmi.
  K3  Anotasi acuan uji  : anotasi ASLI, karena hasil terpublikasi bertumpu
                           padanya. Anotasi terkurasi dipakai untuk
                           perbandingan kualitas label (celah G3).
  K4  Penarikan set uji  : 50 citra, STRATIFIKASI menurut kategori angular
                           SOSORT. Alasannya terukur: pada penarikan acak biasa
                           peluang set uji tidak memuat satu pun citra
                           non-skoliosis mencapai 13,2%.
  K5  Set kalibrasi      : 100 citra dari 431 citra latih, juga distratifikasi,
                           dan tidak pernah dilatih. Menyisakan 331 citra latih.
  K10 Seed               : lima seed tetap 0-4 untuk pengulangan eksperimen.
                           Seed penarikan pembagian TERPISAH dan tidak dipakai
                           untuk melatih.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TXT = ROOT / "data" / "aasce" / "extracted" / "train_txt"
ANN = ROOT / "data" / "zenodo-curated" / "ann_train"
KOREKSI = ROOT / "data" / "zenodo-curated" / "correction_train.csv"
OUT = ROOT / "configs" / "split.yaml"

# Seed penarikan pembagian. BUKAN seed pelatihan -- lihat SEED_EKSPERIMEN.
SEED_SPLIT = 20260928
SEED_EKSPERIMEN = [0, 1, 2, 3, 4]

N_UJI = 50
N_KALIBRASI = 100

# Kategori angular SOSORT 2016, sama dengan Tabel I naskah dan
# scripts/severity_bins.py. Jangan mengarang batas sendiri.
BINS = [
    ("tidak_skoliosis", 0.0, 10.0),
    ("ringan", 10.0, 20.0),
    ("sedang", 20.0, 35.0),
    ("sedang_berat", 35.0, 40.0),
    ("berat", 40.0, 50.0),
    ("berat_sangat_berat", 50.0, 55.0),
    ("sangat_berat", 55.0, math.inf),
]


# --------------------------------------------------------------- pemuatan
def muat():
    nama = [l.strip() for l in (TXT / "filenames.csv").read_text().splitlines()
            if l.strip()]
    gt = np.loadtxt(TXT / "angles.csv", delimiter=",")
    if len(nama) != gt.shape[0]:
        raise SystemExit("jumlah baris nama dan sudut tidak cocok")
    return nama, gt.max(axis=1)


def himpunan_khusus(nama):
    """Tiga himpunan yang menentukan K1 dan K2."""
    _, maks = muat()
    mustahil = {nama[i] for i in range(len(nama)) if maks[i] > 90.0}

    vert_kurang = set()
    for p in sorted(ANN.glob("*.xml")):
        if len(re.findall(r"<annotation id=", p.read_text(errors="replace"))) != 17:
            vert_kurang.add(p.stem + ".jpg")

    layak = set()
    baris = list(csv.DictReader(
        KOREKSI.read_text(encoding="utf-8-sig", errors="replace").splitlines(),
        delimiter=";"))
    for r in baris:
        if (r.get("File name") or "").strip() and \
                (r.get("Suitable for training") or "").strip() == "1":
            layak.add(r["File name"].strip())
    return mustahil, vert_kurang, layak


def kategori(sudut: float) -> str:
    for label, lo, hi in BINS:
        if lo <= sudut < hi:
            return label
    raise ValueError(sudut)


# ------------------------------------------------------------- alokasi
def alokasi_terbesar_sisa(ukuran: dict, total: int) -> dict:
    """Bagi `total` secara proporsional memakai metode sisa terbesar.

    Pembulatan biasa tidak menjumlah tepat ke `total` (proporsi di sini
    membulat ke 51, bukan 50). Metode sisa terbesar memberikan jatah bulat
    yang jumlahnya persis `total` dan tetap sedekat mungkin dengan proporsi.
    """
    n = sum(ukuran.values())
    tepat = {k: total * v / n for k, v in ukuran.items()}
    jatah = {k: int(math.floor(v)) for k, v in tepat.items()}
    sisa = total - sum(jatah.values())
    # Urutkan menurut pecahan terbesar; nama kategori jadi pemutus seri supaya
    # hasilnya deterministik.
    urut = sorted(tepat, key=lambda k: (-(tepat[k] - math.floor(tepat[k])), k))
    for k in urut[:sisa]:
        jatah[k] += 1
    if sum(jatah.values()) != total:
        raise AssertionError("alokasi tidak berjumlah %d" % total)
    return jatah


def tarik(kolam: dict, jatah: dict, rng) -> list:
    """Ambil `jatah[k]` nama dari tiap kategori `kolam[k]`, terurut."""
    terpilih = []
    for k in sorted(kolam):
        kandidat = sorted(kolam[k])
        j = jatah.get(k, 0)
        if j > len(kandidat):
            raise SystemExit("kategori %s hanya punya %d citra, diminta %d"
                             % (k, len(kandidat), j))
        if j:
            idx = rng.choice(len(kandidat), size=j, replace=False)
            terpilih += [kandidat[i] for i in sorted(idx)]
    return sorted(terpilih)


# ------------------------------------------------------------------ utama
def bangun(seed: int = SEED_SPLIT) -> dict:
    nama, maks = muat()
    mustahil, vert_kurang, layak = himpunan_khusus(nama)
    kat = {n: kategori(maks[i]) for i, n in enumerate(nama)}

    # Enam citra dikunci ke bagian LATIH, tidak boleh masuk uji maupun
    # kalibrasi. Dua alasan terpisah:
    #
    # (a) Tiga citra ber-sudut acuan > 90 derajat (K2). Keputusan aslinya
    #     berbunyi "dikeluarkan dari set uji", tetapi alasannya -- sudut
    #     acuannya tidak mungkin benar -- berlaku sama untuk set kalibrasi.
    #     Kalibrasi conformal menghitung skor terhadap sudut acuan, sehingga
    #     satu titik dengan acuan mustahil akan menaikkan kuantil dan
    #     MELEBARKAN SELURUH interval prediksi pada set uji.
    #
    # (b) Tiga citra ber-vertebra < 17 pada anotasi terkurasi (K1). Kalau
    #     salah satunya jatuh ke uji atau kalibrasi, run yang memakai anotasi
    #     terkurasi terpaksa membuangnya, sehingga set ujinya berbeda dari run
    #     anotasi asli dan perbandingan kualitas label (celah G3) tidak lagi
    #     sebanding. Mengunci keduanya ke latih membuat set uji dan kalibrasi
    #     IDENTIK untuk kedua run.
    kunci_latih = mustahil | vert_kurang

    kolam_uji = {}
    for n in nama:
        if n in kunci_latih:
            continue
        kolam_uji.setdefault(kat[n], set()).add(n)

    rng = np.random.default_rng(seed)
    jatah_uji = alokasi_terbesar_sisa({k: len(v) for k, v in kolam_uji.items()},
                                      N_UJI)
    uji = tarik(kolam_uji, jatah_uji, rng)

    # Sisanya 431 citra: 100 kalibrasi (distratifikasi) + 331 latih.
    sisa = [n for n in nama if n not in set(uji)]
    kolam_kal = {}
    for n in sisa:
        if n in kunci_latih:          # lihat alasan (a) dan (b) di atas
            continue
        kolam_kal.setdefault(kat[n], set()).add(n)
    jatah_kal = alokasi_terbesar_sisa({k: len(v) for k, v in kolam_kal.items()},
                                      N_KALIBRASI)
    kalibrasi = tarik(kolam_kal, jatah_kal, rng)
    latih = sorted(n for n in sisa if n not in set(kalibrasi))

    # ---- pemeriksaan yang harus benar sebelum dibekukan ----
    assert len(uji) == N_UJI, len(uji)
    assert len(kalibrasi) == N_KALIBRASI, len(kalibrasi)
    assert len(latih) == len(nama) - N_UJI - N_KALIBRASI, len(latih)
    assert not (set(uji) & set(kalibrasi)), "uji dan kalibrasi beririsan"
    assert not (set(uji) & set(latih)), "uji dan latih beririsan"
    assert not (set(kalibrasi) & set(latih)), "kalibrasi dan latih beririsan"
    assert set(uji) | set(kalibrasi) | set(latih) == set(nama), "ada citra hilang"
    assert not (set(uji) & mustahil), "K2 dilanggar: citra mustahil masuk uji"
    assert not (set(kalibrasi) & mustahil),         "citra ber-sudut mustahil masuk kalibrasi; akan melebarkan semua interval"
    assert not ((set(uji) | set(kalibrasi)) & vert_kurang),         "citra vertebra<17 di uji/kalibrasi; set uji kedua run jadi tak sebanding"
    assert kunci_latih <= set(latih), "enam citra khusus harus seluruhnya di latih"

    def ringkas(daftar):
        d = {}
        for n in daftar:
            d[kat[n]] = d.get(kat[n], 0) + 1
        return {k: d.get(k, 0) for k, _, _ in BINS}

    sidik = hashlib.sha256(
        "\n".join(uji + ["--"] + kalibrasi + ["--"] + latih).encode()).hexdigest()[:16]

    return {
        "dibuat_oleh": "scripts/make_split.py",
        "tanggal": "2026-10-12",
        "catatan": (
            "Pembagian dibekukan. Jangan ubah berkas ini maupun parameter "
            "skrip pembuatnya; angka eksperimen tidak lagi sebanding kalau "
            "pembagiannya bergeser."),
        "sidik_jari": sidik,
        "seed": {
            "penarikan_split": SEED_SPLIT,
            "eksperimen": SEED_EKSPERIMEN,
            "keterangan": (
                "seed penarikan hanya untuk membentuk pembagian ini; lima seed "
                "eksperimen dipakai untuk mengulang pelatihan dan dilaporkan "
                "sebagai rerata plus-minus simpangan baku"),
        },
        "keputusan": {
            "K1_himpunan_citra": "seluruh 481; 3 citra vertebra<17 dikecualikan hanya pada run anotasi terkurasi",
            "K2_sudut_mustahil": "boleh dilatih, dikeluarkan dari set uji",
            "K3_anotasi_acuan_uji": "asli",
            "K4_penarikan_uji": "stratifikasi kategori angular SOSORT, metode sisa terbesar",
            "K5_ukuran_kalibrasi": N_KALIBRASI,
            "K2b_kalibrasi": ("citra ber-sudut mustahil juga dikeluarkan dari set "
                              "kalibrasi, bukan hanya dari set uji, sebab skor "
                              "conformal dihitung terhadap sudut acuan"),
            "K1b_konsistensi": ("citra ber-vertebra<17 dikunci ke latih supaya set "
                                "uji dan kalibrasi identik antara run anotasi asli "
                                "dan terkurasi"),
            "K10_jumlah_seed": len(SEED_EKSPERIMEN),
        },
        "jumlah": {
            "total": len(nama),
            "latih": len(latih),
            "kalibrasi": len(kalibrasi),
            "uji": len(uji),
        },
        "sebaran_kategori": {
            "latih": ringkas(latih),
            "kalibrasi": ringkas(kalibrasi),
            "uji": ringkas(uji),
        },
        "himpunan_khusus": {
            "sudut_acuan_di_atas_90": sorted(mustahil),
            "vertebra_kurang_dari_17": sorted(vert_kurang),
            "jumlah_suitable_for_training": len(layak),
        },
        "latih": latih,
        "kalibrasi": kalibrasi,
        "uji": uji,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="bandingkan dengan configs/split.yaml yang sudah ada")
    ap.add_argument("--ulang", type=int, default=0, metavar="N",
                    help="tulis N pembagian ULANGAN ke configs/split-ulang/ "
                         "dengan seed penarikan berbeda, untuk uji daya tahan "
                         "split (temuan A3). TIDAK menyentuh configs/split.yaml, "
                         "dan hasil utama tetap dilaporkan dari pembagian beku.")
    a = ap.parse_args()

    if a.ulang:
        # Seed penarikan dibuat dari seed beku supaya daftarnya dapat diulang
        # siapa pun, tetapi dijamin berbeda dari pembagian beku itu sendiri.
        dir_ulang = OUT.parent / "split-ulang"
        dir_ulang.mkdir(parents=True, exist_ok=True)
        for r in range(a.ulang):
            benih = SEED_SPLIT + 1000 + r
            d = bangun(benih)
            d["seed"]["penarikan_split"] = benih
            d["seed"]["keterangan"] = (
                "pembagian ULANGAN ke-%d untuk uji daya tahan split (A3); "
                "bukan pembagian beku proyek" % r)
            f = dir_ulang / ("split-r%02d.yaml" % r)
            f.write_text(yaml.safe_dump(d, allow_unicode=True,
                                        sort_keys=False, width=100),
                         encoding="utf-8")
            print("ditulis %s  sidik jari %s" % (f.name, d["sidik_jari"]))
        print("\n%d pembagian ulangan siap di %s" % (a.ulang, dir_ulang))
        return

    d = bangun()

    if a.check:
        if not OUT.exists():
            raise SystemExit("belum ada %s" % OUT)
        lama = yaml.safe_load(OUT.read_text(encoding="utf-8"))
        sama = all(lama.get(k) == d.get(k) for k in ("latih", "kalibrasi", "uji"))
        print("sidik jari berkas : %s" % lama.get("sidik_jari"))
        print("sidik jari hitung : %s" % d["sidik_jari"])
        print("daftar berkas %s" % ("COCOK" if sama else "BERBEDA -- JANGAN DITIMPA"))
        sys.exit(0 if sama else 1)

    if OUT.exists():
        raise SystemExit(
            "%s sudah ada. Pembagian sudah dibekukan; hapus manual kalau memang "
            "sengaja ingin menariknya ulang." % OUT)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8")

    print("ditulis    :", OUT)
    print("sidik jari :", d["sidik_jari"])
    print("latih %d | kalibrasi %d | uji %d"
          % (d["jumlah"]["latih"], d["jumlah"]["kalibrasi"], d["jumlah"]["uji"]))
    print()
    print("%-22s %7s %10s %5s" % ("kategori", "latih", "kalibrasi", "uji"))
    for k, _, _ in BINS:
        print("%-22s %7d %10d %5d"
              % (k, d["sebaran_kategori"]["latih"][k],
                 d["sebaran_kategori"]["kalibrasi"][k],
                 d["sebaran_kategori"]["uji"][k]))


if __name__ == "__main__":
    main()
