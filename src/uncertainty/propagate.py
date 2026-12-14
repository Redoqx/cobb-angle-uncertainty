"""T5 - merambatkan ketidakpastian landmark menjadi ketidakpastian sudut.

Masalahnya: jaringan menyatakan ketidakpastiannya per KOORDINAT LANDMARK,
sedangkan yang dibutuhkan klinisi adalah ketidakpastian SUDUT. Peta dari
landmark ke sudut tidak linear dan tidak mulus - ia memuat arccos, dua argmax,
satu uji tanda untuk mendeteksi kurva S, dan satu ambang tajam `crit < 1`.
Perambatan analitik (delta method) akan meleset tepat di tempat yang paling
penting, yaitu di sekitar ambang-ambang itu, karena di sana turunannya tidak
mewakili perilaku fungsinya.

Karena itu dipakai Monte Carlo: cuplik landmark dari Gaussian yang diprediksi
jaringan, jalankan tiap cuplikan melalui geometri resmi, dan lihat sebaran
sudut yang keluar. Ini menangkap pelompatan cabang secara apa adanya - kalau
sebuah citra memang berada di tepi keputusan C/S, sebagian cuplikan akan jatuh
di satu cabang dan sebagian di cabang lain, dan sebaran sudutnya akan melebar
dengan sendirinya. `frac_cabang_beda` melaporkan hal itu secara terpisah.

Dua hal yang disengaja dan perlu diingat:

1. Pencuplikan dilakukan pada koordinat KANVAS, lalu dipetakan ke piksel asli,
   bukan sebaliknya. Alasannya: varians yang diprediksi jaringan hidup di ruang
   kanvas. Pemetaan baliknya affine sehingga linear, jadi urutan ini sah dan
   tidak memerlukan Jacobian apa pun.
2. Gaussian diagonal berarti kedua koordinat satu landmark dianggap bebas, dan
   antar-landmark juga bebas. Itu ASUMSI, bukan temuan.

   Arahnya JANGAN disimpulkan dari tanda korelasi saja (temuan B4 tinjauan
   1 Nov 2026). Sudut Cobb adalah SELISIH dua arah kemiringan, dan galat titik
   sudut yang berkorelasi positif bisa melebarkan maupun menyempitkan selisih
   itu, bergantung apakah ia menggerakkan kedua vertebra ujung searah atau
   berlawanan. Naskah sempat memuat kedua arah sekaligus -- Metode menulis
   "konservatif", Diskusi menulis "optimistis" -- dan komentar ini ikut
   menebak.

   Yang terukur: cakupan MENTAH sebelum conformal adalah 0,836 pada nominal
   0,90 dan 0,892 pada nominal 0,95 untuk sudut utama, jadi sebarannya memang
   TERLALU SEMPIT. Kesimpulannya sama dengan tebakan lama, tetapi sekarang
   berdasar pengukuran. Itulah yang diperbaiki kalibrasi conformal pada T6.
"""
from __future__ import annotations

import numpy as np

from src.data import transforms as T
from src.geometry.cobb import N_POINTS
from src.geometry.cobb_batch import cobb_angles_batch

T_CUPLIKAN = 1000       # keputusan K8


def cuplik_sudut(rerata_kanvas: np.ndarray, sigma_kanvas: np.ndarray,
                 affine_balik: np.ndarray, tinggi_asli: float,
                 n: int = T_CUPLIKAN,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Cuplikan sudut (n, 3) dari Gaussian landmark yang diprediksi.

    Parameter
    ---------
    rerata_kanvas, sigma_kanvas : (68, 2) pada kanvas, satuan piksel kanvas.
    affine_balik : (2, 3) pemetaan kanvas -> piksel asli.
    tinggi_asli : tinggi citra asli, dipakai kriteria cabang kode resmi.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    mu = np.asarray(rerata_kanvas, np.float64).reshape(N_POINTS, 2)
    sd = np.abs(np.asarray(sigma_kanvas, np.float64)).reshape(N_POINTS, 2)
    cuplikan = mu[None, :, :] + sd[None, :, :] * rng.standard_normal(
        (n, N_POINTS, 2))
    asli = T.terapkan_titik(affine_balik,
                            cuplikan.reshape(-1, 2)).reshape(n, N_POINTS, 2)
    r = cobb_angles_batch(asli, float(tinggi_asli))
    return np.stack([r["main"], r["upper"], r["lower"]], axis=1), r["cabang"]


def ringkas_cuplikan(cuplikan: np.ndarray, cabang: np.ndarray,
                     cabang_titik: int | None = None,
                     alpha: tuple[float, ...] = (0.10, 0.05)) -> dict:
    """Ubah cuplikan sudut menjadi statistik ringkas per sudut.

    Interval kuantil di sini adalah interval MENTAH, belum terkalibrasi. Ia
    tidak boleh dilaporkan sebagai interval 90% atau 95%; cakupan nominalnya
    baru dijamin setelah penyesuaian conformal pada T6. Yang dilaporkan dari
    sini hanyalah simpangan baku sebagai skor ketidakpastian, dan kuantil
    sebagai pembanding "tanpa kalibrasi".
    """
    hasil = {"rerata": cuplikan.mean(axis=0).tolist(),
             "sd": cuplikan.std(axis=0, ddof=1).tolist(),
             "median": np.median(cuplikan, axis=0).tolist()}
    for a in alpha:
        lo = np.quantile(cuplikan, a / 2.0, axis=0)
        hi = np.quantile(cuplikan, 1.0 - a / 2.0, axis=0)
        hasil["kuantil_%d" % round((1 - a) * 100)] = {
            "bawah": lo.tolist(), "atas": hi.tolist(),
            "lebar": (hi - lo).tolist()}
    nilai, hitung = np.unique(cabang, return_counts=True)
    modus = int(nilai[int(np.argmax(hitung))])
    acuan = modus if cabang_titik is None else int(cabang_titik)
    hasil["cabang_modus"] = modus
    hasil["frac_cabang_beda"] = float((cabang != acuan).mean())
    return hasil


def _self_test() -> None:
    """Sifat yang harus benar: sigma nol -> sebaran nol, dan monoton."""
    from src.geometry.cobb import cobb_angles

    rng = np.random.default_rng(7)
    p = []
    for i in range(17):
        t = np.deg2rad(2.0 * i)
        c, s = np.cos(t), np.sin(t)
        for dx, dy in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
            p.append([300 + c * dx - s * dy, 100.0 * i + s * dx + c * dy])
    mu = np.array(p, np.float64)
    satuan = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # 1. Tanpa ketidakpastian landmark, tidak ada ketidakpastian sudut, dan
    #    cuplikannya persis sama dengan hasil versi skalar.
    c0, cab0 = cuplik_sudut(mu, np.zeros_like(mu), satuan, 1800.0, n=16,
                            rng=rng)
    acuan = cobb_angles(mu, 1800.0)
    assert c0.std(axis=0).max() < 1e-12, c0.std(axis=0)
    assert abs(c0[0, 0] - acuan["main"]) < 1e-9

    # 2. Sigma lebih besar -> sebaran sudut lebih lebar. Diuji pada sudut
    #    utama, satu-satunya yang tidak bergantung pemilihan cabang.
    sd_kecil = np.full_like(mu, 1.0)
    sd_besar = np.full_like(mu, 8.0)
    a, _ = cuplik_sudut(mu, sd_kecil, satuan, 1800.0, n=4000,
                        rng=np.random.default_rng(1))
    b, _ = cuplik_sudut(mu, sd_besar, satuan, 1800.0, n=4000,
                        rng=np.random.default_rng(1))
    assert b[:, 0].std() > 3.0 * a[:, 0].std(), (a[:, 0].std(), b[:, 0].std())

    # 3. Ringkasan tetap konsisten: lebar 95% harus >= lebar 90%.
    r = ringkas_cuplikan(b, _)
    for i in range(3):
        assert r["kuantil_95"]["lebar"][i] >= r["kuantil_90"]["lebar"][i] - 1e-9

    print("uji diri propagate.py: LULUS (3 uji)")
    print("  sd sudut utama: sigma 1 px -> %.3f deg | sigma 8 px -> %.3f deg"
          % (a[:, 0].std(), b[:, 0].std()))


if __name__ == "__main__":
    _self_test()
