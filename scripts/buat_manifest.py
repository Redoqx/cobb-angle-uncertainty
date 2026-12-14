"""Manifest reprodusibilitas: data, split, bobot, lingkungan, dan JSON hasil.

    conda run -n skoliosis python -I scripts/buat_manifest.py
    conda run -n skoliosis python -I scripts/buat_manifest.py --tanpa-data   # lewati hash data (~1 GB)

Keluaran:
    docs/manifest.md               ringkasan yang dibaca manusia
    docs/manifest-pip-freeze.txt   daftar paket lengkap lingkungan pembuatnya

Dibuat untuk roadmap revisi 16-29 Nov 2026 (review/roadmap_*.md, Hari 1):
sebelum E0-E4 menghasilkan satu angka pun, harus jelas bobot mana, data mana,
dan revisi kode mana yang dipakai. Skrip ini TIDAK menjalankan model; ia hanya
membaca berkas dan menghitung sidik jari SHA-256.

Sidik jari data dihitung per direktori dataset: SHA-256 atas daftar terurut
"<path relatif>\\t<sha256 isi berkas>". Nama berkas AASCE tidak dicetak, karena
naskah menyatakan kami tidak meredistribusikan data itu dan repositori publik.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]

# Arti awalan lengan, disalin dari docs/temuan-eksperimen.md Bagian 0-1.
ARTI_LENGAN = {
    "dasar": "hetero, NLL, anotasi asli -- pasangan Linux lengan Windows `seed*` (Tabel I)",
    "plafon": "hetero, plafon log-var 4 -> 14",
    "p-resnet": "hetero, backbone ResNet-50 (24,61 M parameter)",
    "m-kurasi": "hetero, anotasi terkurasi -- pasangan Linux lengan Windows `kurasi-*`",
    "m-dropout": "titik tunggal, MSE, dropout 0,2 -- pasangan Linux lengan Windows `dropout-*`",
    "p-lantai": "pilot: lantai log-var -10 -> -20",
    "p-petak16": "pilot: kepala pooling 16x6",
    "p-petak24": "pilot: kepala pooling 24x9",
    "p-gabung": "pilot: 16x6 + lantai -20",
    "ulang": "pembagian ulangan r00..r09 untuk daya uji A3 (configs/split-ulang/)",
}

PAKET_UTAMA = ("torch", "torchvision", "numpy", "scipy", "opencv-python",
               "opencv-python-headless", "pyyaml", "scikit-learn")


def sha256_berkas(p: Path, blok: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def jalankan(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=AKAR, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


KELUARAN = ("docs/manifest.md", "docs/manifest-pip-freeze.txt")


def info_git() -> dict:
    # Keluaran skrip ini sendiri tidak dihitung: tanpa pengecualian ini,
    # manifest yang dibangkitkan ulang selalu melaporkan pohon kotor.
    status = jalankan(["git", "status", "--porcelain"])
    berubah = [b for b in status.splitlines()
               if b and b[3:].strip() not in KELUARAN]
    return {"commit": jalankan(["git", "rev-parse", "HEAD"]),
            "cabang": jalankan(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "bersih": not berubah, "berubah": berubah}


def info_lingkungan() -> dict:
    from importlib import metadata
    versi = {}
    for p in PAKET_UTAMA:
        try:
            versi[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    cuda = "tidak diperiksa"
    try:
        import torch
        cuda = ("%s (%s)" % (torch.version.cuda, torch.cuda.get_device_name(0))
                if torch.cuda.is_available() else "tidak tersedia")
    except Exception as e:  # torch absen = manifest tetap jalan
        cuda = "torch gagal dimuat: %s" % e
    beku = jalankan([sys.executable, "-m", "pip", "freeze"])
    return {"python": platform.python_version(),
            "executable": sys.executable,
            "os": "%s %s" % (platform.system(), platform.release()),
            "cpu": platform.processor() or platform.machine(),
            "cuda": cuda, "paket": versi, "pip_freeze": beku,
            "sha_pip_freeze": hashlib.sha256(beku.encode()).hexdigest()}


def info_split() -> dict:
    out = jalankan([sys.executable, "-I", "scripts/make_split.py", "--check"])
    sidik = {}
    for baris in out.splitlines():
        if "sidik jari berkas" in baris:
            sidik["berkas"] = baris.split(":")[-1].strip()
        if "sidik jari hitung" in baris:
            sidik["hitung"] = baris.split(":")[-1].strip()
    sidik["cocok"] = "COCOK" in out
    return sidik


def info_data(tanpa: bool) -> list[dict]:
    hasil = []
    akar = AKAR / "data"
    for d in sorted(p for p in akar.iterdir() if p.is_dir()):
        berkas = sorted(p for p in d.rglob("*") if p.is_file())
        ukuran = sum(p.stat().st_size for p in berkas)
        sidik = "dilewati (--tanpa-data)"
        if not tanpa:
            h = hashlib.sha256()
            for p in berkas:
                h.update(("%s\t%s\n" % (p.relative_to(d).as_posix(),
                                         sha256_berkas(p))).encode())
            sidik = h.hexdigest()
        hasil.append({"nama": d.name, "berkas": len(berkas),
                      "byte": ukuran, "sha256": sidik})
    return hasil


def kelompok_lengan(nama: str) -> str:
    batang = nama.rsplit("-seed", 1)[0]
    return "ulang" if batang.startswith("ulang") else batang


def info_bobot() -> list[dict]:
    hasil = []
    for p in sorted((AKAR / "results").rglob("*.pt")):
        st = p.stat()
        hasil.append({"path": p.relative_to(AKAR).as_posix(),
                      "lengan": kelompok_lengan(p.stem),
                      "byte": st.st_size,
                      "diubah": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                      "sha256": sha256_berkas(p)})
    return hasil


def info_json() -> list[dict]:
    return [{"path": p.relative_to(AKAR).as_posix(),
             "sha256": sha256_berkas(p)}
            for p in sorted((AKAR / "results").rglob("*.json"))]


def mb(n: int) -> str:
    return "%.1f MB" % (n / 1e6)


def tulis(m: dict, tujuan: Path) -> None:
    g, e, s = m["git"], m["lingkungan"], m["split"]
    L = []
    a = L.append
    a("# Manifest Reprodusibilitas")
    a("")
    a("> Dibangkitkan `scripts/buat_manifest.py` pada %s. **Jangan disunting "
      "tangan**; jalankan ulang skripnya. Tujuan: roadmap revisi Hari 1 "
      "(`review/roadmap_revisi_paper_cobb_angle_16-29_nov_2026.md`) -- setiap "
      "angka E0-E4 harus bisa ditunjuk ke bobot, data, split, dan revisi kode "
      "di bawah." % m["waktu"])
    a("")
    a("## 1. Revisi kode")
    a("")
    a("| Butir | Nilai |")
    a("|---|---|")
    a("| Commit | `%s` |" % g["commit"])
    a("| Cabang | `%s` |" % g["cabang"])
    a("| Pohon kerja bersih | %s |" % ("ya" if g["bersih"] else "**tidak** -- %d berkas berubah saat manifest dibuat" % len(g["berubah"])))
    if not g["bersih"]:
        a("")
        a("Berkas yang berubah saat manifest dibuat:")
        a("")
        a("```")
        L.extend(g["berubah"])
        a("```")
    a("")
    a("## 2. Lingkungan")
    a("")
    a("| Butir | Nilai |")
    a("|---|---|")
    a("| Python | %s (`%s`) |" % (e["python"], e["executable"]))
    a("| OS | %s |" % e["os"])
    a("| CPU | %s |" % e["cpu"])
    a("| CUDA | %s |" % e["cuda"])
    for p, v in e["paket"].items():
        a("| %s | %s |" % (p, v))
    a("| `pip freeze` | `docs/manifest-pip-freeze.txt`, SHA-256 `%s` |" % e["sha_pip_freeze"][:16])
    a("")
    a("## 3. Split data")
    a("")
    a("`configs/split.yaml`, 331 latih / 100 kalibrasi / 50 uji. Diperiksa "
      "`scripts/make_split.py --check` yang menarik ulang dan membandingkan.")
    a("")
    a("| Sidik jari berkas | Sidik jari hitung ulang | Status |")
    a("|---|---|---|")
    a("| `%s` | `%s` | %s |" % (s.get("berkas", "?"), s.get("hitung", "?"),
                                "**cocok**" if s["cocok"] else "**TIDAK COCOK -- hentikan**"))
    a("")
    a("## 4. Data")
    a("")
    a("Diabaikan git (`/data/`). Sidik jari = SHA-256 atas daftar terurut "
      "`<path relatif>\\t<sha256 isi>`, jadi berubahnya satu bait atau satu "
      "nama berkas mengubahnya.")
    a("")
    a("| Dataset | Berkas | Ukuran | SHA-256 |")
    a("|---|---:|---:|---|")
    for d in m["data"]:
        sid = d["sha256"] if d["sha256"].startswith("dilewati") else "`%s`" % d["sha256"]
        a("| `data/%s` | %d | %s | %s |" % (d["nama"], d["berkas"], mb(d["byte"]), sid))
    a("")
    a("## 5. Bobot model")
    a("")
    a("Diabaikan git (`*.pt`), hanya ada di disk mesin ini.")
    a("")
    a("> **Provenans -- baca sebelum memakai bobot ini.** Angka utama naskah "
      "(MAE 6,51 ± 0,48°, Tabel I) berasal dari lengan Windows `t4/seed*`, "
      "yang **bobotnya tidak ada lagi**; hanya JSON-nya yang selamat. Yang "
      "ada di disk adalah pasangan Linux `dasar-*`, dilatih ulang 2026-11-03 "
      "dengan konfigurasi sama (1.836.848 parameter) tetapi mesin dan revisi "
      "kode berbeda -- misalnya `spearman_per_citra` 0,343 (Windows) lawan "
      "0,273 (Linux). Eksperimen baru yang butuh bobot (E1, E2, E4, dan E3 "
      "bila menghitung ulang) karena itu **hanya bisa memakai himpunan Linux**, "
      "dan tabel naskah yang berasal dari `seed*` tidak bisa dihitung ulang "
      "dari bobot. Rincian: `docs/temuan-eksperimen.md` Bagian 1.")
    a("")
    a("| Lengan | Isi | Bobot |")
    a("|---|---|---:|")
    hitung: dict[str, int] = {}
    for b in m["bobot"]:
        hitung[b["lengan"]] = hitung.get(b["lengan"], 0) + 1
    for lengan, n in sorted(hitung.items()):
        a("| `%s` | %s | %d |" % (lengan, ARTI_LENGAN.get(lengan, "--"), n))
    a("")
    a("Lengan ensemble (`t5t7/m-ensemble-*`) tidak punya bobot sendiri: "
      "anggotanya `dasar-seed1..4`, dan kelima barisnya hanya berbeda seed "
      "pencuplikan MC.")
    a("")
    a("<details><summary>SHA-256 tiap berkas bobot (%d)</summary>" % len(m["bobot"]))
    a("")
    a("| Berkas | Ukuran | Diubah | SHA-256 |")
    a("|---|---:|---|---|")
    for b in m["bobot"]:
        a("| `%s` | %s | %s | `%s` |" % (b["path"], mb(b["byte"]), b["diubah"], b["sha256"]))
    a("")
    a("</details>")
    a("")
    a("## 6. Seed")
    a("")
    a("| Tahap | Seed | Sumber |")
    a("|---|---|---|")
    a("| Pembagian data | `SEED_SPLIT` di `scripts/make_split.py` | sidik jari Bagian 3 |")
    a("| Pelatihan | 0-4 (`--seed`) | `scripts/train_hetero.py` |")
    a("| MC, set kalibrasi | sama dengan seed pelatihan | `scripts/eval_uncertainty.py:231` |")
    a("| MC, set uji | seed pelatihan + 1000 | `scripts/eval_uncertainty.py:232` |")
    a("| Simulasi Tabel XII | 20261102 | `scripts/mekanisme_pembalikan.py --seed` |")
    a("")
    a("## 7. JSON hasil (%d berkas)" % len(m["json"]))
    a("")
    a("Masuk riwayat git; inilah bukti di balik tiap angka naskah. SHA-256 "
      "dicatat supaya perubahan diam-diam antara manifest dan submisi terlihat.")
    a("")
    a("<details><summary>Daftar lengkap</summary>")
    a("")
    a("| Berkas | SHA-256 (16 digit) |")
    a("|---|---|")
    for j in m["json"]:
        a("| `%s` | `%s` |" % (j["path"], j["sha256"][:16]))
    a("")
    a("</details>")
    a("")
    a("## 8. Perintah replikasi")
    a("")
    a("Semua dari akar repositori, lingkungan conda `skoliosis`.")
    a("")
    a("```bash")
    a("python -I scripts/make_split.py --check                  # split tidak bergeser")
    a("python -I -m src.geometry.cobb                           # 4 uji diri geometri")
    a("python -I scripts/train_hetero.py --seed 0 --tag dasar   # latih satu seed (ulang 0-4)")
    a("python -I scripts/eval_uncertainty.py --seed 0 --bobot results/t4/dasar-seed0.pt --tag dasar")
    a("python -I scripts/kontrol_rantai_terkoreksi.py --tag dasar")
    a("python -I scripts/mekanisme_pembalikan.py                # Tabel XII dan kontrolnya")
    a("python -I scripts/dosis_lengan.py                        # tab:dose-arms")
    a("python -I scripts/tabel_naskah.py                        # seluruh tabel naskah EN")
    a("python -I scripts/tabel_naskah.py --id                   # versi ID")
    a("python -I scripts/buat_manifest.py                       # manifest ini")
    a("```")
    a("")
    tujuan.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tanpa-data", action="store_true",
                    help="lewati hash isi data (~1 GB)")
    a = ap.parse_args()

    m = {"waktu": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z"),
         "git": info_git(), "lingkungan": info_lingkungan(),
         "split": info_split(), "data": info_data(a.tanpa_data),
         "bobot": info_bobot(), "json": info_json()}

    docs = AKAR / "docs"
    (docs / "manifest-pip-freeze.txt").write_text(
        m["lingkungan"].pop("pip_freeze") + "\n", encoding="utf-8")
    tulis(m, docs / "manifest.md")
    print("ditulis docs/manifest.md: %d bobot, %d JSON, %d dataset, split %s"
          % (len(m["bobot"]), len(m["json"]), len(m["data"]),
             "cocok" if m["split"]["cocok"] else "TIDAK COCOK"))
    if not m["split"]["cocok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
