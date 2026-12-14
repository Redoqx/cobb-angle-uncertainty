"""Bantuan bersama eksperimen diagnosis X1-X4 (16 Nov 2026).

Memuat cache prediksi (scripts/e1_cache_prediksi.py) untuk set KALIBRASI dan
UJI sekaligus, ditambah landmark ACUAN yang dibaca dari dataset AASCE lokal
saat dijalankan. Landmark acuan hanya hidup di memori -- tidak pernah ditulis
ke berkas mana pun (AASCE tidak diredistribusikan).

Urutan kolom citra: 100 kalibrasi lalu 50 uji, identik untuk semua lengan dan
seed (diperiksa). Subset "uji" = kolom 100..149, sama dengan naskah; subset
"gabung" = 150 citra yang tidak pernah dipakai melatih.

Benih pencuplikan mengikuti jalur naskah persis: rng(seed) dilalui berurutan
pada kalibrasi, rng(seed + 1000) pada uji. Dengan sigma-hat, sd yang
dihasilkan sama dengan sd_mc naskah (diperiksa oleh pemanggil).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from src.data import transforms as T  # noqa: E402
from src.data.annotations import muat_asli  # noqa: E402
from src.data.dataset import DIR_CITRA, DIR_TXT  # noqa: E402

CACHE = AKAR / "results" / "e1-cache"
LENGAN = ("dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble")
SEED = (0, 1, 2, 3, 4)
B, BENIH = 2000, 20261116
N_KAL, N_UJI = 100, 50
DEG = 180.0 / np.pi


@lru_cache(maxsize=1)
def _tabel_acuan():
    semua = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines()
             if l.strip()]
    return {n: i for i, n in enumerate(semua)}, np.loadtxt(DIR_TXT / "landmarks.csv",
                                                          delimiter=",")


def acuan_asli(nama: str) -> np.ndarray:
    """(68, 2) landmark acuan pada piksel asli; tidak disimpan."""
    indeks, lm = _tabel_acuan()
    with Image.open(DIR_CITRA / nama) as im:
        lebar, tinggi = im.size
    return muat_asli(lm[indeks[nama]], lebar, tinggi)


def maju(balik: np.ndarray) -> np.ndarray:
    """Kebalikan affine balik (2,3): piksel asli -> kanvas."""
    m = np.vstack([np.asarray(balik, np.float64), [0.0, 0.0, 1.0]])
    return np.linalg.inv(m)[:2]


def muat(lengan: str, seed: int) -> dict:
    """Gabungan kalibrasi + uji (150 citra) untuk satu lengan-seed."""
    c = np.load(CACHE / ("%s-seed%d.npz" % (lengan, seed)), allow_pickle=False)
    d = {}
    for k in ("mu", "sigma", "balik", "tinggi", "sudut_pred", "sudut_acuan",
              "cabang", "galat_px", "nama"):
        d[k] = np.concatenate([c["kalibrasi_" + k], c["uji_" + k]])
    pred_asli, ref_asli = [], []
    for i, nama in enumerate(d["nama"]):
        pred_asli.append(T.terapkan_titik(d["balik"][i], d["mu"][i]))
        ref_asli.append(acuan_asli(str(nama)))
    d["pred_asli"] = np.stack(pred_asli)
    d["ref_asli"] = np.stack(ref_asli)
    # Pemeriksaan: galat landmark dari acuan yang dibaca ulang = cache.
    g = np.linalg.norm(d["pred_asli"] - d["ref_asli"], axis=-1).mean(-1)
    if np.abs(g - d["galat_px"]).max() > 1e-6:
        raise SystemExit("acuan %s-seed%d tidak cocok dengan galat_px cache"
                         % (lengan, seed))
    d["ref_kanvas"] = np.stack([T.terapkan_titik(maju(d["balik"][i]), d["ref_asli"][i])
                                for i in range(len(d["nama"]))])
    return d


def rng_citra(seed: int):
    """Generator per citra mengikuti urutan naskah: kal rng(seed), uji rng(seed+1000)."""
    r_kal, r_uji = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    for i in range(N_KAL + N_UJI):
        yield r_kal if i < N_KAL else r_uji


def vektor_kemiringan(p: np.ndarray) -> np.ndarray:
    """(..., 68, 2) -> (..., 17, 2) vektor kanan - kiri kode resmi."""
    q = p.reshape(p.shape[:-2] + (17, 4, 2))
    return (q[..., 1, :] + q[..., 3, :]) / 2 - (q[..., 0, :] + q[..., 2, :]) / 2


def rho_baris(x, y):
    """Spearman per baris terakhir; x, y (..., n). NaN bila salah satu konstan."""
    rx = rankdata(x, axis=-1); ry = rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True); ry = ry - ry.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def indeks_bootstrap(n: int, benih: int = BENIH) -> np.ndarray:
    return np.random.default_rng(benih + n).integers(0, n, size=(B, n))


def T_ci(x, y, idx):
    """x, y (seed, n): rerata rho antar seed, CI persentil 95% bootstrap citra."""
    t0 = float(np.nanmean(rho_baris(x, y)))
    tb = np.nanmean(rho_baris(x[:, idx], y[:, idx]), axis=0)
    lo, hi = np.nanpercentile(tb, [2.5, 97.5])
    return {"T": round(t0, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def selisih_ci(x1, y1, x2, y2, idx):
    """Selisih berpasangan rho(x1,y1) - rho(x2,y2), indeks bootstrap sama."""
    t0 = float(np.nanmean(rho_baris(x1, y1)) - np.nanmean(rho_baris(x2, y2)))
    tb = (np.nanmean(rho_baris(x1[:, idx], y1[:, idx]), 0)
          - np.nanmean(rho_baris(x2[:, idx], y2[:, idx]), 0))
    lo, hi = np.nanpercentile(tb, [2.5, 97.5])
    return {"T": round(t0, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


SUBSET = {"uji": slice(N_KAL, N_KAL + N_UJI), "gabung": slice(0, N_KAL + N_UJI)}
