"""Uji modul ketidakpastian T4-T7.

    python scripts/check_uq.py

Melengkapi `check_data.py` (yang menguji pemuat data) dengan pemeriksaan atas
hal-hal yang baru: rugi NLL, geometri tervektorisasi, perambatan Monte Carlo,
kalibrasi conformal, dan metrik ketidakpastian.

Dua jenis uji dicampur di sini dengan sengaja:

  - Uji SIFAT: hal yang harus benar secara matematis tanpa perlu data, misalnya
    "sigma nol berarti sebaran sudut nol" atau "interval 95% tidak boleh lebih
    sempit daripada interval 90%".
  - Uji KECOCOKAN: versi tervektorisasi harus memberi hasil yang persis sama
    dengan versi skalar, termasuk pemilihan cabang.

Yang TIDAK diuji di sini: apakah ketidakpastian modelnya bagus. Itu pertanyaan
empiris yang dijawab `scripts/eval_uncertainty.py` pada data sungguhan, dan
jawabannya boleh saja negatif. Pemeriksa ini hanya menjamin perkakasnya tidak
bohong.
"""
from __future__ import annotations

import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

import src.runtime  # noqa: E402,F401  WAJIB sebelum NumPy dan torch

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.eval import uq  # noqa: E402
from src.geometry import cobb, cobb_batch  # noqa: E402
from src.models.landmark_net import JaringanLandmark  # noqa: E402
from src.models.losses import LOG_VAR_MAKS, LOG_VAR_MIN, nll_gaussian  # noqa: E402
from src.uncertainty import conformal, propagate  # noqa: E402

lolos = 0
gagal = 0


def uji(nama: str, kondisi: bool, keterangan: str = "") -> None:
    global lolos, gagal
    if kondisi:
        lolos += 1
        print("  LULUS  %s" % nama)
    else:
        gagal += 1
        print("  GAGAL  %s  %s" % (nama, keterangan))


def tulang(kelengkungan: float = 2.0) -> np.ndarray:
    p = []
    for i in range(17):
        t = np.deg2rad(kelengkungan * i)
        c, s = np.cos(t), np.sin(t)
        for dx, dy in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
            p.append([300 + c * dx - s * dy, 100.0 * i + s * dx + c * dy])
    return np.array(p, np.float64)


print("A. Rugi NLL Gaussian")
mu = torch.zeros(4, 8, 2)
t_nol = torch.zeros_like(mu)
t_satu = torch.ones_like(mu)
uji("prediksi tepat dengan varians 1 memberi rugi nol",
    abs(nll_gaussian(mu, torch.zeros_like(mu), t_nol).item()) < 1e-9)
uji("galat 1 dengan varians 1: minimum tepat di log_var = 0",
    nll_gaussian(mu, torch.zeros_like(mu), t_satu).item()
    < min(nll_gaussian(mu, torch.full_like(mu, v), t_satu).item()
          for v in (-2.0, -1.0, 1.0, 2.0)))
uji("menaikkan varians menurunkan rugi saat galat besar",
    nll_gaussian(mu, torch.full_like(mu, 3.0), t_satu * 10).item()
    < nll_gaussian(mu, torch.zeros_like(mu), t_satu * 10).item())
besar = nll_gaussian(mu, torch.full_like(mu, -1e4), t_satu).item()
jepit = nll_gaussian(mu, torch.full_like(mu, LOG_VAR_MIN), t_satu).item()
uji("log_var dijepit sehingga rugi tidak meledak",
    np.isfinite(besar) and abs(besar - jepit) < 1e-6,
    "%r vs %r" % (besar, jepit))
uji("batas jepitan masuk akal", LOG_VAR_MIN < 0 < LOG_VAR_MAKS)

print("B. Geometri tervektorisasi cocok dengan versi skalar")
rng = np.random.default_rng(5)
kump, tinggi, cabang_terpakai = [], [], set()
for kelengkungan in (0.0, 1.0, 4.0, 12.0, 25.0):
    for goyang in (0.0, 3.0, 12.0):
        for _ in range(6):
            kump.append(tulang(kelengkungan) + rng.normal(0, goyang, (68, 2)))
            tinggi.append(1800.0 + rng.uniform(-300, 300))
pts, tinggi = np.stack(kump), np.array(tinggi)
b = cobb_batch.cobb_angles_batch(pts, tinggi)
beda_maks, cabang_cocok = 0.0, True
for i in range(pts.shape[0]):
    r = cobb.cobb_angles(pts[i], tinggi[i])
    cabang_terpakai.add(r["branch"])
    for j, k in enumerate(("main", "upper", "lower")):
        beda_maks = max(beda_maks, abs(r[k] - b[k][i]))
    cabang_cocok &= ({0: "C", 1: "S-atas", 2: "S-bawah"}[int(b["cabang"][i])]
                     == r["branch"])
uji("sudut identik pada %d bentuk (beda maks %.2e)" % (pts.shape[0], beda_maks),
    beda_maks < 1e-9)
uji("pemilihan cabang identik", cabang_cocok)
uji("ketiga cabang benar-benar tersentuh uji ini",
    cabang_terpakai == {"C", "S-atas", "S-bawah"}, str(cabang_terpakai))

print("C. Perambatan Monte Carlo")
satuan = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
mu_t = tulang(2.0)
c_nol, _ = propagate.cuplik_sudut(mu_t, np.zeros_like(mu_t), satuan, 1800.0,
                                  n=32, rng=np.random.default_rng(0))
acuan = cobb.cobb_angles(mu_t, 1800.0)
uji("sigma nol memberi sebaran sudut nol", c_nol.std(axis=0).max() < 1e-12)
uji("sigma nol memberi sudut yang sama dengan hitungan titik",
    abs(c_nol[0, 0] - acuan["main"]) < 1e-9)
c_kecil, _ = propagate.cuplik_sudut(mu_t, np.full_like(mu_t, 1.0), satuan,
                                    1800.0, n=3000,
                                    rng=np.random.default_rng(1))
c_besar, cab = propagate.cuplik_sudut(mu_t, np.full_like(mu_t, 8.0), satuan,
                                      1800.0, n=3000,
                                      rng=np.random.default_rng(1))
uji("sigma lebih besar melebarkan sebaran sudut utama",
    c_besar[:, 0].std() > 2.0 * c_kecil[:, 0].std())
r = propagate.ringkas_cuplikan(c_besar, cab)
uji("interval 95% tidak lebih sempit daripada 90%",
    all(r["kuantil_95"]["lebar"][i] >= r["kuantil_90"]["lebar"][i] - 1e-9
        for i in range(3)))
uji("frac_cabang_beda berada di [0,1]", 0.0 <= r["frac_cabang_beda"] <= 1.0)

print("D. Kalibrasi conformal")
rng = np.random.default_rng(9)
n = 20000
sig_kal = rng.uniform(0.5, 5.0, (n, 3))
pred_kal = rng.normal(0, 10, (n, 3))
acu_kal = pred_kal + rng.standard_normal((n, 3)) * sig_kal
sig_uji = rng.uniform(0.5, 5.0, (n, 3))
pred_uji = rng.normal(0, 10, (n, 3))
acu_uji = pred_uji + rng.standard_normal((n, 3)) * sig_uji
for tingkat, alpha in ((90, 0.10), (95, 0.05)):
    c = conformal.ConformalSudut(alpha).fit(acu_kal, pred_kal, sig_kal)
    lo, hi = c.interval(pred_uji, sig_uji)
    cov = conformal.picp(acu_uji, lo, hi)
    uji("cakupan %d%% mengenai target pada data sintetis (%s)"
        % (tingkat, np.round(cov, 4)), np.all(np.abs(cov - (1 - alpha)) < 0.01))
    m = conformal.ConformalSudut(alpha, ternormalisasi=False).fit(acu_kal,
                                                                  pred_kal)
    lo_m, hi_m = m.interval(pred_uji)
    uji("interval ternormalisasi lebih sempit daripada mutlak pada %d%%"
        % tingkat,
        bool(np.all(conformal.mpiw(lo, hi) < conformal.mpiw(lo_m, hi_m))))
uji("kalibrasi terlalu kecil melaporkan inf, bukan diam-diam memakai maksimum",
    conformal.kuantil_conformal(np.arange(10.0), 0.01) == float("inf"))
uji("cakupan serentak tidak melampaui cakupan per sudut",
    conformal.cakupan_serentak(acu_uji, lo, hi) <= min(cov) + 1e-12)
uji("galat baku cakupan pada n=50, alpha=0,05 sekitar 3 titik persen",
    0.029 < conformal.galat_baku_cakupan(50, 0.05) < 0.033)

print("E. Metrik ketidakpastian")
g = rng.uniform(1, 20, 300)
uji("Spearman sempurna saat sigma sebanding galat",
    uq.korelasi_peringkat(g * 3.0, g)["spearman"] > 0.999)
uji("Spearman mendekati nol saat sigma diacak",
    abs(uq.korelasi_peringkat(rng.permutation(g), g)["spearman"]) < 0.3)
m = uq.subset_dekat_ambang(np.array([5.0, 12.0, 20.0, 25.0, 40.0, 60.0]))
uji("subset dekat-ambang dan subset jauh saling melengkapi",
    bool((m["gabungan"] | m["jauh"]).all())
    and not bool((m["gabungan"] & m["jauh"]).any()))
uji("kategori SOSORT naik di ambang, bukan sebelumnya",
    uq.kategori_sosort(np.array([9.99, 10.0, 24.9, 25.0, 45.0])).tolist()
    == [0, 1, 1, 2, 3])
r = uq.tertangkap_oleh_interval(np.array([9.0, 30.0]), np.array([8.0, 29.0]),
                                np.array([14.0, 31.0]), np.array([11.0, 30.0]))
uji("interval yang melintasi ambang menandai kesalahan kategori",
    r["salah_kategori"] == 1 and r["salah_tertangkap"] == 1)

print("F. Model: kepala varians dan dropout")
m_h = JaringanLandmark(heteroskedastik=True, pralatih=False)
x = torch.rand(2, 1, 1024, 384)
with torch.no_grad():
    k = m_h(x)
uji("kepala heteroskedastik mengeluarkan log_var berbentuk (B,68,2)",
    k["log_var"].shape == (2, 68, 2))
m_d = JaringanLandmark(dropout=0.2, pralatih=False)
torch.nn.init.normal_(m_d.kepala.weight, 0.0, 0.01)   # bobot awal nol: uji sia-sia
m_d.train()
with torch.no_grad():
    beda_latih = float((m_d(x)["titik"] - m_d(x)["titik"]).abs().max())
m_d.eval()
with torch.no_grad():
    beda_eval = float((m_d(x)["titik"] - m_d(x)["titik"]).abs().max())
uji("dropout mengubah keluaran saat mode latih", beda_latih > 0)
uji("dropout tidak mengubah keluaran saat mode evaluasi", beda_eval == 0.0)

print()
print("lolos %d, gagal %d" % (lolos, gagal))
sys.exit(1 if gagal else 0)
