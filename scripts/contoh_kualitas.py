"""Kumpulkan citra contoh untuk tiap sel Tabel VI (nilai kualitas x kelayakan).

Tabel VI naskah hanya memuat angka: 298 `good` layak, 74 `bad` yang tetap
layak setelah dikoreksi, 25 `medium` yang justru tidak layak. Angka itu tidak
memperlihatkan **kenapa**. Skrip ini mengambil citra contoh per sel dan
menggambarkannya bertiga: citra apa adanya, anotasi ASLI (merah), dan anotasi
TERKURASI (hijau). Selisih kedua overlay itulah alasan nilai dan tanda
kelayakannya.

Keluaran: results/contoh-kualitas/  (PNG per sel + ringkasan-matriks.png +
INDEX.md). Tidak dipakai naskah; bahan presentasi.

Pemilihan contoh **deterministik tanpa seed**: kandidat tiap sel diurutkan
menurut pergeseran rerata per landmark (asli -> terkurasi), lalu diambil yang
terkecil, mediannya, dan terbesar. Jadi tiap sel memperlihatkan rentangnya,
bukan satu citra yang kebetulan terpilih.

Jalankan:
    python scripts/contoh_kualitas.py
    python scripts/contoh_kualitas.py --per-sel 5
"""
from __future__ import annotations

import argparse
import shutil
import csv
import re
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.geometry.cobb import N_VERTEBRA, denormalize  # noqa: E402

IMG_DIR = ROOT / "data" / "aasce" / "extracted" / "train"
TXT_DIR = ROOT / "data" / "aasce" / "extracted" / "train_txt"
ANN_DIR = ROOT / "data" / "zenodo-curated" / "ann_train"
KOREKSI = ROOT / "data" / "zenodo-curated" / "correction_train.csv"
OUT_DIR = ROOT / "results" / "contoh-kualitas"

VERTEBRA_LABELS = ["T%d" % i for i in range(1, 13)] + ["L%d" % i for i in range(1, 6)]
NILAI = ("good", "medium", "bad")
MERAH, HIJAU = "#ff4d4d", "#39d353"

_POLA = re.compile(r'<annotation id="([^"]+)">\s*<pos>([^<]+)</pos>')


# ------------------------------------------------------------------ pemuatan
def muat_koreksi() -> dict[str, dict[str, str]]:
    """`correction_train.csv` -> {nama berkas: baris}. Pemisah titik koma, ber-BOM."""
    baris = csv.DictReader(
        KOREKSI.read_text(encoding="utf-8-sig", errors="replace").splitlines(),
        delimiter=";")
    hasil = {}
    for r in baris:
        nama = (r.get("File name") or "").strip()
        if nama:
            hasil[nama] = r
    return hasil


def muat_asli() -> tuple[list[str], np.ndarray]:
    nama = [l.strip() for l in (TXT_DIR / "filenames.csv").read_text().splitlines()
            if l.strip()]
    lm = np.loadtxt(TXT_DIR / "landmarks.csv", delimiter=",")
    if len(nama) != lm.shape[0]:
        raise SystemExit("jumlah baris nama dan landmark tidak cocok")
    return nama, lm


def baca_xml(stem: str) -> tuple[list[str], np.ndarray]:
    """XML terkurasi -> (daftar id vertebra, (n,4,2)) dalam urutan berkas."""
    pasangan = _POLA.findall((ANN_DIR / (stem + ".xml")).read_text(errors="replace"))
    ids = [k for k, _ in pasangan]
    pts = np.stack([np.array([float(x) for x in v.split()]).reshape(4, 2)
                    for _, v in pasangan])
    return ids, pts


# ------------------------------------------------------------- pengukuran
def pergeseran(asli: np.ndarray, kur: np.ndarray) -> float:
    """Pergeseran rerata per landmark (px), dipasangkan lewat pusat kotak.

    Anotasi terkurasi tidak selalu 17 vertebra dan urutan titiknya berbeda
    (BR,BL bukan BL,BR), jadi selisih baris-demi-baris akan salah. Yang
    dipasangkan di sini adalah kotak terdekat, dan kotak terkurasi yang tidak
    punya pasangan diabaikan -- bukan ditambal.
    """
    pusat = asli.mean(1)
    jarak = []
    for q in kur:
        d = np.hypot(pusat[:, 0] - q.mean(0)[0], pusat[:, 1] - q.mean(0)[1])
        j = int(np.argmin(d))
        a = asli[j][[0, 1, 3, 2]]          # ke urutan TL,TR,BR,BL milik XML
        jarak.append(float(np.hypot(*(a - q).T).mean()))
    return float(np.mean(jarak)) if jarak else float("nan")


def wakil(kandidat: list[tuple[str, float]], n: int) -> list[tuple[str, float, str]]:
    """Ambil n contoh di sepanjang rentang pergeseran, dengan keterangannya."""
    urut = sorted(kandidat, key=lambda t: (t[1], t[0]))
    if not urut:
        return []
    if n >= len(urut):
        idx = list(range(len(urut)))
    else:
        idx = [round(i * (len(urut) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
    label = {0: "pergeseran terkecil", len(urut) - 1: "pergeseran terbesar"}
    return [(urut[i][0], urut[i][1], label.get(i, "pertengahan")) for i in dict.fromkeys(idx)]


# ------------------------------------------------------------- penggambaran
def gambar(nama: str, row136: np.ndarray, baris: dict[str, str],
           geser: float, keterangan: str, tujuan: Path) -> None:
    stem = Path(nama).stem
    img = cv2.imread(str(IMG_DIR / nama), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    asli = denormalize(row136, w, h).reshape(N_VERTEBRA, 4, 2)
    ids, kur = baca_xml(stem)

    fig, axes = plt.subplots(1, 3, figsize=(13, 9))
    for ax in axes:
        ax.imshow(img, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_title("citra apa adanya\n%d x %d px" % (w, h), fontsize=9)
    for v in range(N_VERTEBRA):
        axes[1].add_patch(plt.Polygon(asli[v][[0, 1, 3, 2]], closed=True,
                                      fill=False, edgecolor=MERAH, lw=1))
        axes[1].text(asli[v][:, 0].min() - 0.05 * w, asli[v][:, 1].mean(),
                     VERTEBRA_LABELS[v], color=MERAH, fontsize=7,
                     ha="right", va="center")
    axes[1].set_title("ASLI AASCE — selalu 17 kotak", fontsize=9)
    for k, q in zip(ids, kur):
        axes[2].add_patch(plt.Polygon(q, closed=True, fill=False,
                                      edgecolor=HIJAU, lw=1))
        axes[2].text(q[:, 0].min() - 0.05 * w, q[:, 1].mean(), k,
                     color=HIJAU, fontsize=7, ha="right", va="center")
    axes[2].set_title("TERKURASI Kordon — %d kotak" % len(ids), fontsize=9)

    layak = "LAYAK latih" if (baris.get("Suitable for training") or "").strip() == "1" \
        else "TIDAK layak latih"
    fig.suptitle("%s\nnilai anotasi: %s   |   %s   |   koreksi: %s\n"
                 "pergeseran rerata %.1f px per landmark  (%s di selnya)"
                 % (stem, (baris.get("Annotation") or "?").strip(), layak,
                    (baris.get("Correction state") or "?").strip(),
                    geser, keterangan), fontsize=10)
    fig.tight_layout()
    fig.savefig(tujuan, dpi=140, bbox_inches="tight")
    plt.close(fig)


def matriks(terpilih: dict[tuple[str, str], list], nama: list[str],
            lm: np.ndarray, out: Path) -> None:
    """Satu halaman 2x3: wakil tiap sel, susunannya persis seperti Tabel VI."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 13))
    for kol, nilai in enumerate(NILAI):
        for row, kel in enumerate(("layak", "tak-layak")):
            ax = axes[row][kol]
            ax.set_xticks([])
            ax.set_yticks([])
            isi = terpilih.get((nilai, kel)) or []
            if not isi:
                ax.text(0.5, 0.5, "sel kosong\n(0 citra)", ha="center",
                        va="center", fontsize=11, color="#888")
                ax.set_title("%s / %s" % (nilai, kel), fontsize=10)
                continue
            # Wakil = pergeseran TERBESAR di selnya, bukan mediannya: pada
            # sebagian besar sel mediannya bergeser 0,0 px, sehingga kotak merah
            # tertutup persis di bawah hijau dan halaman ini tidak memperlihatkan
            # apa pun. Rentang penuh tiap sel tetap ada di folder per-sel.
            berkas, geser, _ = isi[-1]
            img = cv2.imread(str(IMG_DIR / berkas), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape
            ax.imshow(img, cmap="gray")
            asli = denormalize(lm[nama.index(berkas)], w, h).reshape(N_VERTEBRA, 4, 2)
            for v in range(N_VERTEBRA):
                ax.add_patch(plt.Polygon(asli[v][[0, 1, 3, 2]], closed=True,
                                         fill=False, edgecolor=MERAH, lw=0.8))
            # Hijau digambar putus-putus di atas merah supaya tetap terbaca
            # sebagai dua anotasi pada citra yang tidak dikoreksi sama sekali.
            for q in baca_xml(Path(berkas).stem)[1]:
                ax.add_patch(plt.Polygon(q, closed=True, fill=False,
                                         edgecolor=HIJAU, lw=0.9, ls=(0, (3, 2))))
            ax.set_title("%s / %s\n%s\ngeser maks %.1f px"
                         % (nilai, kel, Path(berkas).stem[:28], geser), fontsize=9)
    fig.suptitle("Nilai kualitas anotasi terhadap kelayakan latih\n"
                 "merah = anotasi asli AASCE, hijau = anotasi terkurasi Kordon",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sel", type=int, default=3,
                    help="jumlah citra contoh per sel (bawaan 3)")
    args = ap.parse_args()

    for p in (IMG_DIR, TXT_DIR, ANN_DIR, KOREKSI):
        if not p.exists():
            raise SystemExit("Tidak ditemukan: %s\n"
                             "Jalankan dulu: bash scripts/download_data.sh" % p)

    nama, lm = muat_asli()
    koreksi = muat_koreksi()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Kelompokkan ke enam sel, sambil mengukur pergeseran tiap citra.
    sel: dict[tuple[str, str], list[tuple[str, float]]] = {}
    tanpa_xml = []
    for i, n in enumerate(nama):
        baris = koreksi.get(n)
        if baris is None:
            continue
        nilai = (baris.get("Annotation") or "").strip().lower()
        if nilai not in NILAI:
            continue
        kel = "layak" if (baris.get("Suitable for training") or "").strip() == "1" \
            else "tak-layak"
        if not (ANN_DIR / (Path(n).stem + ".xml")).exists():
            tanpa_xml.append(n)
            continue
        img = cv2.imread(str(IMG_DIR / n), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        asli = denormalize(lm[i], w, h).reshape(N_VERTEBRA, 4, 2)
        sel.setdefault((nilai, kel), []).append(
            (n, pergeseran(asli, baca_xml(Path(n).stem)[1])))

    terpilih = {k: wakil(v, args.per_sel) for k, v in sel.items()}

    idx = ["# Citra contoh per sel Tabel VI (nilai kualitas x kelayakan latih)",
           "",
           "Dibangkitkan oleh `scripts/contoh_kualitas.py`. **Bahan presentasi, "
           "bukan bagian naskah.**", "",
           "Tiap PNG punya tiga panel: citra apa adanya, anotasi **asli** AASCE "
           "(merah), anotasi **terkurasi** Kordon (hijau). Angka pergeseran adalah "
           "jarak rerata per landmark antara keduanya.", "",
           "| Nilai | Kelayakan | Jumlah citra di sel | Contoh diambil | Folder |",
           "|---|---|---|---|---|"]
    for nilai in NILAI:
        for kel in ("layak", "tak-layak"):
            isi = terpilih.get((nilai, kel)) or []
            n_sel = len(sel.get((nilai, kel)) or [])
            folder = "%s-%s" % (nilai, kel)
            if isi:
                (OUT_DIR / folder).mkdir(exist_ok=True)
            for urut, (berkas, geser, ket) in enumerate(isi, 1):
                gambar(berkas, lm[nama.index(berkas)], koreksi[berkas], geser, ket,
                       OUT_DIR / folder / ("%02d-%s.png" % (urut, Path(berkas).stem)))
            idx.append("| %s | %s | %d | %d | %s |"
                       % (nilai, kel, n_sel, len(isi),
                          ("`%s/`" % folder) if isi else "—"))

    matriks(terpilih, nama, lm, OUT_DIR / "ringkasan-matriks.png")
    # Naskah memuat matriks ini sebagai gambar; seluruh gambar naskah hidup di
    # results/figur/ supaya \graphicspath dan scripts/check_paper.py
    # menemukannya tanpa jalur relatif khusus.
    figur = ROOT / "results" / "figur"
    figur.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT_DIR / "ringkasan-matriks.png",
                    figur / "contoh-kualitas.png")
    idx += ["", "`ringkasan-matriks.png` memuat satu wakil tiap sel pada satu "
            "halaman, susunannya sama dengan Tabel VI.", ""]
    if tanpa_xml:
        idx += ["Dilewati karena tidak ada XML terkurasi (%d citra): %s"
                % (len(tanpa_xml), ", ".join("`%s`" % x for x in tanpa_xml[:5])), ""]
    (OUT_DIR / "INDEX.md").write_text("\n".join(idx), encoding="utf-8")
    print("Selesai ->", OUT_DIR)


if __name__ == "__main__":
    main()
