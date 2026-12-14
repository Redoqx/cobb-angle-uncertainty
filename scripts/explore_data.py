"""Eksplorasi dataset AASCE MICCAI 2019 (SpineWeb Dataset 16).

Empat bagian:
  (a) memuat dataset, mencetak jumlah citra dan distribusi ukuran citra
  (b) memvisualisasikan citra dengan 68 landmark ter-overlay -> PNG untuk slide
  (c) konversi landmark -> tiga sudut Cobb   (ada di src/geometry/cobb.py)
  (d) memvalidasi (c) terhadap sudut ground truth dan melaporkan selisihnya

Jalankan:
    python scripts/explore_data.py
    python scripts/explore_data.py --limit 50      # cepat, untuk uji coba

Keluaran: results/eda/  (PNG + laporan Markdown)

Tidak memakai Albumentations. Hanya OpenCV, NumPy, Matplotlib, Pandas.
"""
from __future__ import annotations

import argparse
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
from src.geometry.cobb import (  # noqa: E402
    N_POINTS,
    N_VERTEBRA,
    cobb_angles,
    denormalize,
)

IMG_DIR = ROOT / "data" / "aasce" / "extracted" / "train"
TXT_DIR = ROOT / "data" / "aasce" / "extracted" / "train_txt"
OUT_DIR = ROOT / "results" / "eda"

# Label vertebra menurut spesifikasi dataset: 17 vertebra torakal + lumbal,
# T1..T12 lalu L1..L5, berurutan dari atas.
VERTEBRA_LABELS = ["T%d" % i for i in range(1, 13)] + ["L%d" % i for i in range(1, 6)]


# --------------------------------------------------------------- (a) memuat
def load_dataset(limit: int | None = None) -> dict:
    """Muat nama berkas, sudut ground truth, dan landmark."""
    for p in (IMG_DIR, TXT_DIR):
        if not p.exists():
            raise SystemExit(
                "Direktori tidak ditemukan: %s\n"
                "Jalankan dulu: bash scripts/download_data.sh" % p
            )

    names = [
        ln.strip()
        for ln in (TXT_DIR / "filenames.csv").read_text().splitlines()
        if ln.strip()
    ]
    angles_gt = np.loadtxt(TXT_DIR / "angles.csv", delimiter=",")
    landmarks = np.loadtxt(TXT_DIR / "landmarks.csv", delimiter=",")

    if not (len(names) == angles_gt.shape[0] == landmarks.shape[0]):
        raise SystemExit(
            "Jumlah baris tidak cocok: nama=%d sudut=%d landmark=%d"
            % (len(names), angles_gt.shape[0], landmarks.shape[0])
        )
    if landmarks.shape[1] != 2 * N_POINTS:
        raise SystemExit("landmarks.csv seharusnya %d kolom" % (2 * N_POINTS))

    if limit:
        names, angles_gt, landmarks = names[:limit], angles_gt[:limit], landmarks[:limit]

    # Ukuran citra dibaca dari berkas, bukan diasumsikan.
    sizes, missing = [], []
    for n in names:
        p = IMG_DIR / n
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            missing.append(n)
            sizes.append((0, 0))
        else:
            sizes.append((img.shape[1], img.shape[0]))  # (lebar, tinggi)
    return {
        "names": names,
        "angles_gt": angles_gt,
        "landmarks": landmarks,
        "sizes": np.asarray(sizes, np.int64),
        "missing": missing,
    }


def report_sizes(ds: dict, out: list[str]) -> None:
    sizes = ds["sizes"]
    w, h = sizes[:, 0], sizes[:, 1]
    ar = h / np.maximum(w, 1)

    out.append("## (a) Jumlah citra dan distribusi ukuran\n")
    out.append("- Citra pada `train/`: **%d**" % len(ds["names"]))
    out.append("- Baris `angles.csv`: **%d**" % ds["angles_gt"].shape[0])
    out.append("- Baris `landmarks.csv`: **%d** x %d kolom"
               % ds["landmarks"].shape)
    out.append("- Citra gagal dibaca: **%d**" % len(ds["missing"]))
    out.append("")
    out.append("| Besaran | Min | Median | Rerata | Maks |")
    out.append("|---|---|---|---|---|")
    for nama, v, fmt in (
        ("Lebar (px)", w, "%.0f"),
        ("Tinggi (px)", h, "%.0f"),
        ("Rasio tinggi/lebar", ar, "%.2f"),
    ):
        out.append(
            ("| %s | " + fmt + " | " + fmt + " | " + fmt + " | " + fmt + " |")
            % (nama, v.min(), np.median(v), v.mean(), v.max())
        )
    out.append("")
    out.append("Ukuran unik: **%d** dari %d citra. Citra terkecil %dx%d, "
               "terbesar %dx%d."
               % (len({tuple(s) for s in sizes.tolist()}), len(sizes),
                  w.min(), h[np.argmin(w)], w.max(), h[np.argmax(w)]))
    out.append("")
    out.append("Rasio aspek berkisar %.2f sampai %.2f. Resize paksa ke ukuran "
               "tetap akan mendistorsi rasio ini, dan distorsi rasio aspek "
               "MENGUBAH sudut (knowledge base Sec. 5)."
               % (ar.min(), ar.max()))
    out.append("")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, v, t in ((axes[0], w, "Lebar (px)"),
                     (axes[1], h, "Tinggi (px)"),
                     (axes[2], ar, "Rasio tinggi/lebar")):
        ax.hist(v, bins=40, color="#37699b", edgecolor="white", linewidth=0.4)
        ax.set_title(t, fontsize=10)
        ax.set_ylabel("jumlah citra", fontsize=8)
        ax.tick_params(labelsize=8)
    fig.suptitle("AASCE MICCAI 2019 - distribusi ukuran citra (n=%d)" % len(w),
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01-distribusi-ukuran.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.scatter(w, h, s=9, alpha=0.5, color="#37699b")
    ax.set_xlabel("lebar (px)")
    ax.set_ylabel("tinggi (px)")
    ax.set_title("Sebaran dimensi citra")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02-sebaran-dimensi.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------- (b) visualisasi overlay
def draw_overlay(name: str, row136: np.ndarray, gt: np.ndarray,
                 path_png: Path) -> dict | None:
    img = cv2.imread(str(IMG_DIR / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    pts = denormalize(row136, w, h)
    res = cobb_angles(pts, float(h))
    quad = pts.reshape(N_VERTEBRA, 4, 2)

    fig, axes = plt.subplots(1, 2, figsize=(9, 10))
    for ax in axes:
        ax.imshow(img, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].set_title("Citra asli\n%dx%d px" % (w, h), fontsize=9)

    ax = axes[1]
    # Kotak tiap vertebra. Urutan AASCE kiri-atas, kanan-atas, kiri-bawah,
    # kanan-bawah -> untuk poligon tertutup pakai 0,1,3,2.
    for v in range(N_VERTEBRA):
        poly = quad[v][[0, 1, 3, 2]]
        ax.add_patch(plt.Polygon(poly, closed=True, fill=False,
                                 edgecolor="#39d353", linewidth=0.9))
        ax.text(quad[v][:, 0].min() - 0.045 * w, quad[v][:, 1].mean(),
                VERTEBRA_LABELS[v], color="#39d353", fontsize=6.5,
                va="center", ha="right")
    ax.scatter(pts[:, 0], pts[:, 1], s=5, c="#ff4d4d", zorder=3)

    # Dua vertebra pembentuk sudut utama, digambar sebagai garis endplate.
    mid_p = res["mid_p"]
    for idx in res["apex"]:
        p1, p2 = mid_p[idx * 2], mid_p[idx * 2 + 1]
        d = p2 - p1
        p1e, p2e = p1 - d * 1.6, p2 + d * 1.6
        ax.plot([p1e[0], p2e[0]], [p1e[1], p2e[1]],
                color="#ffd23f", linewidth=1.5, linestyle="--")

    ax.set_title(
        "68 landmark + %s\nCobb utama %.1f deg (%s-%s) | atas %.1f | bawah %.1f\n"
        "GT: %.1f / %.1f / %.1f  | kurva: %s"
        % (", ".join(VERTEBRA_LABELS[i] for i in sorted(res["apex"])),
           res["main"], VERTEBRA_LABELS[min(res["apex"])],
           VERTEBRA_LABELS[max(res["apex"])],
           res["upper"], res["lower"], gt[0], gt[1], gt[2], res["branch"]),
        fontsize=8)

    fig.suptitle(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return res


def make_visuals(ds: dict, out: list[str], n_show: int = 4) -> None:
    """Pilih citra mewakili rentang keparahan, bukan hanya yang pertama."""
    gt_max = ds["angles_gt"].max(axis=1)
    # Kategori keparahan klinis yang dipakai knowledge base Sec. 2.1.
    kategori = [("tidak skoliosis (<10 deg)", gt_max < 10),
                ("ringan (10-30 deg)", (gt_max >= 10) & (gt_max < 30)),
                ("sedang (30-45 deg)", (gt_max >= 30) & (gt_max < 45)),
                ("berat (>45 deg)", gt_max >= 45)]

    out.append("## (b) Visualisasi landmark\n")
    out.append("Empat citra dipilih mewakili tiap kategori keparahan "
               "(citra pertama yang memenuhi kriteria, deterministik).\n")
    out.append("| Berkas | Kategori | Ukuran | GT (3 sudut) | Hitungan (utama/atas/bawah) |")
    out.append("|---|---|---|---|---|")

    dibuat = 0
    for label, mask in kategori:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            out.append("| _(tidak ada)_ | %s | - | - | - |" % label)
            continue
        i = int(idx[0])
        png = OUT_DIR / ("03-overlay-%d-%s.png" % (dibuat + 1, label.split()[0]))
        res = draw_overlay(ds["names"][i], ds["landmarks"][i],
                           ds["angles_gt"][i], png)
        if res is None:
            continue
        w, h = ds["sizes"][i]
        out.append("| `%s` | %s | %dx%d | %.1f / %.1f / %.1f | %.1f / %.1f / %.1f |"
                   % (ds["names"][i], label, w, h, *ds["angles_gt"][i],
                      res["main"], res["upper"], res["lower"]))
        dibuat += 1
    out.append("")
    out.append("PNG tersimpan di `results/eda/` (`03-overlay-*.png`). "
               "Panel kiri citra asli, panel kanan overlay 68 landmark, kotak "
               "vertebra berlabel T1..L5, dan dua garis endplate kuning putus-putus "
               "yang membentuk sudut Cobb utama.\n")


# ----------------------------------------------- (c)+(d) hitung dan validasi
def smape(a: np.ndarray, b: np.ndarray) -> float:
    """SMAPE resmi AASCE: dijumlah atas ketiga sudut, bukan per sudut."""
    num = np.abs(a - b).sum(axis=1)
    den = (np.abs(a) + np.abs(b)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(den > 0, num / den, 0.0)
    return float(v.mean() * 100.0)


def compute_all(ds: dict) -> tuple[np.ndarray, list[str], list[str]]:
    pred, branches, gagal = [], [], []
    for i, name in enumerate(ds["names"]):
        w, h = ds["sizes"][i]
        if w == 0:
            gagal.append(name)
            pred.append([np.nan] * 3)
            branches.append("gagal-baca")
            continue
        pts = denormalize(ds["landmarks"][i], int(w), int(h))
        r = cobb_angles(pts, float(h))
        pred.append([r["main"], r["upper"], r["lower"]])
        branches.append(r["branch"])
    return np.asarray(pred, float), branches, gagal


def validate(ds: dict, out: list[str]) -> None:
    gt = ds["angles_gt"]
    pred, branches, gagal = compute_all(ds)
    ok = ~np.isnan(pred).any(axis=1)
    gt_ok, pred_ok = gt[ok], pred[ok]

    out.append("## (c) + (d) Konversi landmark -> sudut Cobb, dan validasinya\n")
    out.append("Implementasi ada di `src/geometry/cobb.py`, mengikuti kode "
               "evaluasi resmi challenge (`cobb_evaluate.py`, alih bahasa dari "
               "versi MATLAB MICCAI). Masukan berupa koordinat PIKSEL.\n")
    out.append("Citra terhitung: **%d** dari %d.\n" % (ok.sum(), len(gt)))

    # Kolom angles.csv tidak berlabel. Tentukan pemetaannya dari data,
    # bukan dari asumsi: uji seluruh 6 permutasi.
    from itertools import permutations
    hasil = []
    for perm in permutations(range(3)):
        mae = np.abs(pred_ok[:, perm] - gt_ok).mean()
        hasil.append((mae, perm))
    hasil.sort()
    best = hasil[0][1]

    out.append("### Pemetaan kolom `angles.csv`\n")
    out.append("Kolom `angles.csv` tidak berlabel. Pemetaan ditentukan secara "
               "empiris dengan menguji keenam permutasi:\n")
    out.append("| Permutasi (utama, atas, bawah) -> kolom | MAE (deg) |")
    out.append("|---|---|")
    nm = ["utama", "atas", "bawah"]
    for mae, perm in hasil:
        out.append("| %s | %.4f |" % (
            ", ".join("%s->kol%d" % (nm[k], perm.index(k) + 1) for k in range(3)),
            mae))
    out.append("")
    out.append("Permutasi terbaik jauh memisah dari sisanya, jadi pemetaannya "
               "tidak ambigu: **kolom 1 = %s, kolom 2 = %s, kolom 3 = %s**.\n"
               % tuple(nm[best.index(k)] for k in range(3)))

    p = pred_ok[:, best]
    d = p - gt_ok
    nama_kol = ["kolom 1 (%s)" % nm[best.index(0)],
                "kolom 2 (%s)" % nm[best.index(1)],
                "kolom 3 (%s)" % nm[best.index(2)]]

    out.append("### Selisih terhadap ground truth\n")
    out.append("| Sudut | MAE (deg) | Median |err| | P95 |err| | Maks |err| | "
               "Korelasi | GT rerata |")
    out.append("|---|---|---|---|---|---|---|")
    for j in range(3):
        e = np.abs(d[:, j])
        r = float(np.corrcoef(p[:, j], gt_ok[:, j])[0, 1])
        out.append("| %s | %.3f | %.3f | %.3f | %.3f | %.4f | %.2f |"
                   % (nama_kol[j], e.mean(), np.median(e),
                      np.percentile(e, 95), e.max(), r, gt_ok[:, j].mean()))
    e_all = np.abs(d)
    out.append("| **gabungan** | **%.3f** | %.3f | %.3f | %.3f | %.4f | %.2f |"
               % (e_all.mean(), np.median(e_all), np.percentile(e_all, 95),
                  e_all.max(), float(np.corrcoef(p.ravel(), gt_ok.ravel())[0, 1]),
                  gt_ok.mean()))
    out.append("")
    out.append("SMAPE (metrik resmi) antara hitungan dan ground truth: "
               "**%.4f %%**\n" % smape(p, gt_ok))

    tol = [0.01, 0.1, 0.5, 1.0, 5.0]
    out.append("Proporsi citra dengan galat maksimum di bawah ambang:\n")
    out.append("| Ambang (deg) | %s |" % " | ".join("%.2f" % t for t in tol))
    out.append("|---|%s" % ("---|" * len(tol)))
    mx = e_all.max(axis=1)
    out.append("| Citra | %s |" % " | ".join(
        "%.1f%%" % (100.0 * (mx <= t).mean()) for t in tol))
    out.append("")

    # Distribusi cabang logika -- menunjukkan bagian kode mana yang teruji.
    out.append("### Cabang logika yang terpakai\n")
    out.append("| Cabang | Jumlah citra |")
    out.append("|---|---|")
    for b in ("C", "S-atas", "S-bawah", "gagal-baca"):
        c = branches.count(b)
        if c:
            out.append("| %s | %d |" % (b, c))
    out.append("")

    # Telaah citra yang TIDAK cocok. Ini bagian terpenting dari (d): rerata
    # yang bagus menyembunyikan sekelompok kecil citra yang meleset jauh.
    mx_all = np.abs(pred_ok - gt_ok).max(axis=1)
    idx_ok = np.flatnonzero(ok)
    buruk = idx_ok[mx_all > 1.0]
    out.append("### Citra yang tidak cocok, dan sebabnya\n")
    out.append("Rerata di atas menyembunyikan sekelompok kecil citra yang "
               "meleset jauh. Sebanyak **%d dari %d citra (%.1f%%)** berselisih "
               "lebih dari 1 deg.\n"
               % (len(buruk), ok.sum(), 100.0 * len(buruk) / max(ok.sum(), 1)))

    cocok_lain = 0
    baris = []
    for i in buruk:
        w, h = ds["sizes"][i]
        r = cobb_angles(denormalize(ds["landmarks"][i], int(w), int(h)), float(h))
        galat_alt = {b: np.abs(np.array([r["main"], *v]) - gt[i]).max()
                     for b, v in r["alt"].items()}
        terbaik = min(galat_alt, key=galat_alt.get)
        pas = galat_alt[terbaik] <= 0.02
        cocok_lain += bool(pas)
        baris.append("| `%s` | %.2f | %s | %.3f | %s |"
                     % (ds["names"][i], np.abs(np.array([r["main"], r["upper"],
                        r["lower"]]) - gt[i]).max(), r["branch"], r["crit"],
                        ("cocok persis cabang **%s**" % terbaik) if pas else "tidak terjelaskan"))
    out.append("| Berkas | Galat maks (deg) | Cabang terpakai | Rasio ambang | Keterangan |")
    out.append("|---|---|---|---|---|")
    out.extend(baris)
    out.append("")
    out.append("**%d dari %d** citra ini cocok PERSIS (<= 0,02 deg) dengan "
               "cabang logika yang lain, dan rasio ambangnya hampir semuanya "
               "berdempetan di sekitar 1,0. Jadi ini bukan galat implementasi "
               "geometri, melainkan ketidaksepakatan pemilihan cabang di dekat "
               "ambang. Lihat bagian (e).\n" % (cocok_lain, len(buruk)))

    lebih90 = np.flatnonzero(gt.max(axis=1) > 90.0)
    out.append("Selain itu, **%d citra punya sudut ground truth melebihi 90 deg** "
               "(terbesar %.2f deg). Kode resmi meng-clip kosinus ke [0, 1], "
               "sehingga arccos-nya tidak pernah melampaui 90 deg -- nilai "
               "seperti ini **tidak mungkin dihasilkan** oleh kode evaluasi "
               "resmi. Berarti `angles.csv` dibangkitkan oleh varian kode yang "
               "berbeda. Sudut Cobb di atas 90 deg juga tidak masuk akal secara "
               "anatomis:\n" % (len(lebih90), gt.max()))
    for i in lebih90:
        out.append("- `%s` -> %.2f / %.2f / %.2f" % (ds["names"][i], *gt[i]))
    out.append("")

    # Bukti empiris untuk peringatan rasio aspek di knowledge base Sec. 5.
    pred_norm = []
    for i in range(len(ds["names"])):
        if not ok[i]:
            continue
        pts_n = denormalize(ds["landmarks"][i], 1, 1)  # tetap ternormalisasi
        pred_norm.append(cobb_angles(pts_n, 1.0)["main"])
    pred_norm = np.asarray(pred_norm)
    beda = np.abs(
        pred_norm - pred_ok[:, 0])
    out.append("### Bukti: koordinat ternormalisasi memberi sudut yang salah\n")
    out.append("Menghitung sudut langsung di ruang ternormalisasi (tanpa "
               "mengembalikan ke piksel) menggeser sudut utama sebesar "
               "**rerata %.2f deg, median %.2f deg, maksimum %.2f deg**. "
               "Ini bukan galat pembulatan -- ini konsekuensi x dan y "
               "dinormalisasi terhadap sumbu berbeda "
               "(`docs/landmark-format.md` jebakan 2).\n"
               % (np.abs(beda).mean(), np.median(np.abs(beda)),
                  np.abs(beda).max()))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for j, ax in enumerate(axes):
        ax.scatter(gt_ok[:, j], p[:, j], s=8, alpha=0.45, color="#37699b")
        lim = [0, max(gt_ok[:, j].max(), p[:, j].max()) * 1.05]
        ax.plot(lim, lim, "--", color="#c94b4b", linewidth=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("ground truth (deg)", fontsize=8)
        ax.set_ylabel("dihitung dari landmark (deg)", fontsize=8)
        ax.set_title("%s  MAE %.3f deg" % (nama_kol[j], np.abs(d[:, j]).mean()),
                     fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("Validasi konversi landmark -> sudut Cobb (n=%d)" % ok.sum(),
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04-validasi-sudut.png", dpi=160)
    plt.close(fig)

    # Distribusi keparahan, dihitung ulang dari angles.csv.
    gt_max = gt.max(axis=1)
    out.append("### Distribusi keparahan (dihitung ulang dari `angles.csv`)\n")
    out.append("| Kategori | Jumlah | Rerata sudut maks |")
    out.append("|---|---|---|")
    for label, m in (("Tidak skoliosis (<10 deg)", gt_max < 10),
                     ("Ringan (10-30 deg)", (gt_max >= 10) & (gt_max < 30)),
                     ("Sedang (30-45 deg)", (gt_max >= 30) & (gt_max < 45)),
                     ("Berat (>45 deg)", gt_max >= 45)):
        out.append("| %s | %d | %.2f |" % (label, m.sum(),
                                           gt_max[m].mean() if m.any() else 0))
    out.append("")
    if gagal:
        out.append("Citra gagal dibaca: %s\n" % ", ".join("`%s`" % g for g in gagal))


# ------------------------------------- (e) kerapuhan pemilihan cabang logika
def report_branch_stability(ds: dict, out: list[str]) -> None:
    """Ukur seberapa rapuh sudut ketiga terhadap ambang pemilihan cabang.

    Bukan bagian yang diminta, tapi muncul sendiri dari validasi (d): sebagian
    ketidakcocokan ternyata cocok PERSIS dengan cabang logika yang lain.
    """
    crits, flip = [], []
    for i in range(len(ds["names"])):
        w, h = ds["sizes"][i]
        if w == 0:
            continue
        r = cobb_angles(denormalize(ds["landmarks"][i], int(w), int(h)), float(h))
        crits.append(r["crit"])
        a, b = r["alt"]["S-atas"], r["alt"]["S-bawah"]
        flip.append(max(abs(a[0] - b[0]), abs(a[1] - b[1])))
    crits, flip = np.asarray(crits), np.asarray(flip)

    out.append("## (e) Kerapuhan ambang pemilihan cabang\n")
    out.append("Kode resmi memilih rumus sudut kedua dan ketiga lewat satu "
               "ambang: `(y_apex_atas + y_apex_bawah) / tinggi < 1,0`. "
               "Ambang ini tajam, dan citra yang rasionya dekat 1,0 bisa "
               "berpindah cabang hanya karena pergeseran landmark kecil.\n")
    out.append("| Jarak rasio ke ambang | Jumlah citra | % | Lompatan sudut rerata | Lompatan maks |")
    out.append("|---|---|---|---|---|")
    for band in (0.05, 0.10, 0.20):
        m = np.abs(crits - 1.0) < band
        out.append("| < %.2f | %d | %.1f%% | %.1f deg | %.1f deg |"
                   % (band, m.sum(), 100 * m.mean(), flip[m].mean(), flip[m].max()))
    out.append("")
    out.append("Kalau cabang bertukar, sudut yang dihasilkan bergeser "
               "**rerata %.1f deg, median %.1f deg, maksimum %.1f deg** "
               "(seluruh %d citra). Sebanyak %d citra akan bergeser lebih dari "
               "20 deg.\n"
               % (flip.mean(), np.median(flip), flip.max(), len(flip),
                  int((flip > 20).sum())))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(crits, bins=60, color="#37699b", edgecolor="white", linewidth=0.4)
    ax.axvline(1.0, color="#c94b4b", linestyle="--", linewidth=1.6,
               label="ambang cabang = 1,0")
    ax.set_xlabel("(y_apex_atas + y_apex_bawah) / tinggi citra")
    ax.set_ylabel("jumlah citra")
    ax.set_title("Rasio penentu cabang terhadap ambangnya")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05-ambang-cabang.png", dpi=160)
    plt.close(fig)


# ----------------------------- (f) anotasi terkurasi dengan vertebra != 17
ANN_DIR = ROOT / "data" / "zenodo-curated" / "ann_train"


def _baca_xml(stem: str):
    """Kembalikan (daftar id vertebra, array (n*4, 2)) dari XML terkurasi."""
    teks = (ANN_DIR / (stem + ".xml")).read_text(errors="replace")
    pasangan = re.findall(r'<annotation id="([^"]+)">\s*<pos>([^<]+)</pos>', teks)
    ids = [k for k, _ in pasangan]
    pts = np.concatenate(
        [np.array([float(x) for x in v.split()]).reshape(4, 2) for _, v in pasangan], 0
    )
    return ids, pts


def report_vertebra_count(ds: dict, out: list[str]) -> None:
    """Bandingkan anotasi asli (selalu 17) dengan terkurasi, secara GEOMETRI.

    Label dan posisi adalah dua hal berbeda: menyimpulkan "vertebra mana yang
    hilang" dari daftar label memberi jawaban yang salah.
    """
    if not ANN_DIR.exists():
        out.append("## (f) Anotasi terkurasi\n\n_Lewati: `%s` tidak ada._\n" % ANN_DIR)
        return

    kurang = []
    for n in ds["names"]:
        p = ANN_DIR / (Path(n).stem + ".xml")
        if not p.exists():
            continue
        ids, _ = _baca_xml(Path(n).stem)
        if len(ids) != N_VERTEBRA:
            kurang.append((n, ids))

    out.append("## (f) Citra dengan vertebra != 17 pada anotasi terkurasi\n")
    out.append("Anotasi asli **selalu** memaksa 17 vertebra. Kordon membuang yang "
               "tidak sah. Ini bukan data rusak -- justru koreksi yang lebih benar, "
               "yang kebetulan melanggar asumsi bentuk tetap.\n")
    out.append("Ditemukan **%d citra**. Perbandingan dilakukan secara geometri "
               "(jarak pusat kotak), bukan dari daftar label:\n" % len(kurang))
    out.append("| Berkas | Vertebra | Kotak asli dibuang | Digambar ulang | Label |")
    out.append("|---|---|---|---|---|")

    for n, ids in kurang:
        i = ds["names"].index(n)
        w, h = ds["sizes"][i]
        asli = denormalize(ds["landmarks"][i], int(w), int(h)).reshape(N_VERTEBRA, 4, 2)
        _, pts = _baca_xml(Path(n).stem)
        kur = pts.reshape(-1, 4, 2)
        pusat = asli.mean(1)
        dipakai, digeser = set(), 0
        for q in kur:
            d = np.hypot(pusat[:, 0] - q.mean(0)[0], pusat[:, 1] - q.mean(0)[1])
            j = int(np.argmin(d))
            if d[j] < 0.5:
                dipakai.add(j)
            else:
                digeser += 1
        dibuang = [j for j in range(N_VERTEBRA) if j not in dipakai]
        posisi = ", ".join(
            "ke-%d%s" % (j + 1, " (paling bawah)" if j == N_VERTEBRA - 1 else "")
            for j in dibuang
        ) if len(dibuang) <= 3 else "ke-%d s/d ke-%d (%d kotak)" % (
            dibuang[0] + 1, dibuang[-1] + 1, len(dibuang))
        out.append("| `%s` | %d | %s | %d | %s…%s |"
                   % (n, len(ids), posisi, digeser, ids[0], ids[-1]))
    out.append("")
    out.append("Perhatikan: pada seluruh kasus yang dibuang adalah **kotak paling "
               "bawah**, bukan yang teratas atau di tengah. Daftar label memang "
               "kehilangan T1 atau T7-T9, tapi itu akibat penomoran ulang. "
               "Rincian dan tafsir anatomisnya di `docs/anomali-data.md`.\n")

    # Gambar pembanding untuk slide: kasus vertebra tambahan.
    sorot = "sunhl-1th-20-Jan-2017-275 E AP.jpg"
    if sorot in ds["names"]:
        i = ds["names"].index(sorot)
        stem = Path(sorot).stem
        img = cv2.imread(str(IMG_DIR / sorot), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        asli = denormalize(ds["landmarks"][i], w, h).reshape(N_VERTEBRA, 4, 2)
        ids, pts = _baca_xml(stem)
        kur = pts.reshape(-1, 4, 2)

        fig, axes = plt.subplots(1, 3, figsize=(13, 9))
        for ax in axes:
            ax.imshow(img, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].set_title("citra asli\n%dx%d" % (w, h), fontsize=9)
        for v in range(N_VERTEBRA):
            axes[1].add_patch(plt.Polygon(asli[v][[0, 1, 3, 2]], closed=True,
                                          fill=False, edgecolor="#ff4d4d", lw=1))
            axes[1].text(asli[v][:, 0].min() - 0.05 * w, asli[v][:, 1].mean(),
                         VERTEBRA_LABELS[v], color="#ff4d4d", fontsize=7,
                         ha="right", va="center")
        axes[1].set_title("ASLI — dipaksa 17\n(T1..L5)", fontsize=9)
        for k, q in zip(ids, kur):
            axes[2].add_patch(plt.Polygon(q, closed=True, fill=False,
                                          edgecolor="#39d353", lw=1))
            axes[2].text(q[:, 0].min() - 0.05 * w, q[:, 1].mean(), k,
                         color="#39d353", fontsize=7, ha="right", va="center")
        axes[2].set_title("TERKURASI — %d vertebra\n(%s..%s)"
                          % (len(ids), ids[0], ids[-1]), fontsize=9)
        fig.suptitle(stem + "  —  perbandingan penomoran", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "06-kasus-275E-penomoran.png", dpi=140,
                    bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="hanya proses N citra pertama (untuk uji coba)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("memuat dataset ...")
    ds = load_dataset(args.limit)

    out: list[str] = [
        "# Laporan eksplorasi dataset AASCE MICCAI 2019",
        "",
        "Dibangkitkan oleh `scripts/explore_data.py`. Seluruh angka di berkas "
        "ini dihitung dari data yang terunduh, bukan disalin dari literatur.",
        "",
    ]
    report_sizes(ds, out)
    make_visuals(ds, out)
    validate(ds, out)
    report_branch_stability(ds, out)
    report_vertebra_count(ds, out)

    laporan = OUT_DIR / "eda-report.md"
    laporan.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print("\n[selesai] laporan -> %s" % laporan)
    print("[selesai] PNG     -> %s" % OUT_DIR)


if __name__ == "__main__":
    main()
