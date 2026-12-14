"""K1 -- audit pengenal pasien yang diduga: radiograf yang sama di bawah nomor berbeda. PASCA-HOC.

    conda run -n skoliosis python scripts/k1_duplikat.py
Tiap pasang dari 481 citra: SIFT pada citra tersetarakan (tinggi 512), uji rasio
0,75, lalu transformasi serupa (geser+skala+putar) dengan RANSAC (2,5 px). Skor =
jumlah inlier. Pasang "duplikat" = inlier >= AMBANG. Ambang diturunkan dari
sebaran seluruh pasang (lihat keluaran) dan diperiksa mata.
Keluaran results/k1-duplikat.json: nama berkas dan inlier saja (tanpa piksel).
"""
from __future__ import annotations
import json
import sys
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from src.data.dataset import DIR_CITRA, DIR_TXT  # noqa: E402
from scripts.k1_lipatan import kelompok  # noqa: E402

NAMA = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
AMBANG = 30
F = None


def fitur(n):
    im = cv2.imread(str(DIR_CITRA / n), cv2.IMREAD_GRAYSCALE)
    s = 512 / im.shape[0]
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = cv2.createCLAHE(3.0, (8, 8)).apply(im)
    k, d = cv2.SIFT_create(nfeatures=800, contrastThreshold=0.02).detectAndCompute(im, None)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-9)).astype(np.float32)
    return np.array([x.pt for x in k], np.float32), d


def siap():
    global F
    cv2.setNumThreads(1)
    z = np.load(AKAR / "results" / "e1-cache" / "sift.npz")
    F = [(z["p%d" % i], z["d%d" % i]) for i in range(len(NAMA))]


def pasang(ij):
    i, j = ij
    (pa, da), (pb, db) = F[i], F[j]
    s = da @ db.T
    o = np.argpartition(-s, 1, 1)[:, :2]
    v = np.take_along_axis(s, o, 1); u = np.argsort(-v, 1)
    o, v = np.take_along_axis(o, u, 1), np.take_along_axis(v, u, 1)
    dist = np.sqrt(np.maximum(2 - 2 * v, 0))
    m = dist[:, 0] < 0.75 * dist[:, 1]
    if m.sum() < 6:
        return i, j, 0, 0.0
    cv2.setRNGSeed(0)
    M, inl = cv2.estimateAffinePartial2D(pa[m], pb[o[m, 0]], method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=2000)
    if M is None:
        return i, j, 0, 0.0
    sk = float(np.hypot(M[0, 0], M[1, 0]))
    return i, j, int(inl.sum()) if 0.5 < sk < 2 else 0, sk


def main():
    with Pool(20) as p:
        f = p.map(fitur, NAMA)
    np.savez(AKAR / "results" / "e1-cache" / "sift.npz", **{"p%d" % i: a for i, (a, _) in enumerate(f)}, **{"d%d" % i: b for i, (_, b) in enumerate(f)})
    with Pool(20, siap) as p:
        h = p.map(pasang, list(combinations(range(len(NAMA)), 2)), chunksize=500)
    g = [kelompok(n) for n in NAMA]
    inl = np.array([x[2] for x in h]); sama = np.array([g[x[0]] == g[x[1]] for x in h])
    print("antar kelompok, persentil 50/99/99,9/99,99:", np.percentile(inl[~sama], [50, 99, 99.9, 99.99]), "maks", inl[~sama].max())
    for t in (12, 15, 20, 25, 30, 40, 60, 100):
        print(">=%d antar %d dalam %d" % (t, (inl[~sama] >= t).sum(), (inl[sama] >= t).sum()))
    res = {"ambang": AMBANG, "n_pasang": len(h), "antar_kelompok": sorted(
        [[NAMA[i], NAMA[j], k] for i, j, k, _ in h if g[i] != g[j] and k >= 12], key=lambda x: -x[2]),
        "dalam_kelompok_ge_ambang": int((inl[sama] >= AMBANG).sum()), "pasang_dalam_kelompok": int(sama.sum())}
    (AKAR / "results" / "k1-duplikat.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    for a, b, k in res["antar_kelompok"][:80]:
        print(k, a, "|", b)


if __name__ == "__main__":
    main()
