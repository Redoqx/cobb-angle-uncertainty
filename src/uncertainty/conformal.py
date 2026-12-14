"""T6 - kalibrasi conformal terpisah (split conformal) untuk interval sudut.

Yang dijamin dan yang tidak dijamin
-----------------------------------
Split conformal menjamin cakupan MARGINAL: pada rata-rata seluruh penarikan
data, interval memuat nilai benar dengan peluang minimal 1 - alpha. Ia TIDAK
menjamin cakupan bersyarat per citra. Satu citra sulit boleh saja tidak
tercakup; yang dijamin adalah proporsinya atas populasi. Pembedaan ini wajib
disebut di naskah, karena pembaca klinis mudah membaca "interval 95%" sebagai
jaminan per pasien.

Syaratnya exchangeability antara set kalibrasi dan set uji. Di sini syarat itu
dipenuhi secara konstruksi: keduanya ditarik dari satu kumpulan 481 citra oleh
`scripts/make_split.py` dengan satu seed, tanpa pemilihan berdasarkan hasil
model. Yang MERUSAKNYA, dan karena itu dilarang keras di seluruh proyek ini:
menyentuh set kalibrasi saat pelatihan atau pemilihan epoch, dan memilih
hiperparameter dengan melihat hasil set uji.

Skor yang dipakai
-----------------
Skor ternormalisasi, yaitu residu dibagi ketidakpastian dugaan model:

    s_i = |y_i - yhat_i| / (sigma_i + eps)

Kuantil skor lalu menjadi faktor pengali: interval = yhat +- q * sigma. Dengan
begitu lebar interval berbeda antar citra - itulah gunanya kepala
heteroskedastik. Sebagai pembanding, modul ini juga menyediakan skor MUTLAK
(sigma = 1), yang memberi interval selebar sama untuk semua citra. Kalau
versi ternormalisasi tidak mengalahkan versi mutlak dalam lebar rata-rata pada
cakupan yang sama, maka ketidakpastian model tidak memberi informasi apa pun,
dan itu temuan negatif yang harus dilaporkan, bukan disembunyikan.

Koreksi sampel hingga
---------------------
Kuantil yang dipakai bukan kuantil empiris biasa melainkan peringkat
ke-ceil((n+1)(1-alpha)) dari n skor kalibrasi. Tanpa suku (n+1) itu, jaminan
cakupannya hilang pada n kecil. Dengan n = 100 dan alpha = 0,05 peringkatnya
96; artinya hanya empat skor terbesar yang berada di atas ambang, sehingga
kuantil ini memang ditentukan oleh sedikit titik dan ragamnya besar. Itu
konsekuensi langsung dari ukuran data, dan dilaporkan sebagai batasan.
"""
from __future__ import annotations

import math

import numpy as np

EPS = 1e-6


def kuantil_conformal(skor: np.ndarray, alpha: float) -> float:
    """Kuantil conformal dengan koreksi (n+1), yaitu peringkat ke-k dari n.

    Bila (n+1)(1-alpha) melampaui n, kuantilnya tak terhingga: data kalibrasi
    terlalu sedikit untuk tingkat cakupan yang diminta. Dikembalikan `inf`
    daripada diam-diam memakai nilai maksimum, supaya kegagalan ini terlihat.
    """
    s = np.sort(np.asarray(skor, np.float64).ravel())
    n = s.size
    if n == 0:
        raise ValueError("skor kalibrasi kosong")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def skor_ternormalisasi(acuan: np.ndarray, prediksi: np.ndarray,
                        sigma: np.ndarray | None) -> np.ndarray:
    """|acuan - prediksi| / sigma, atau residu mutlak bila sigma None."""
    r = np.abs(np.asarray(acuan, np.float64) - np.asarray(prediksi, np.float64))
    if sigma is None:
        return r
    return r / (np.asarray(sigma, np.float64) + EPS)


class ConformalSudut:
    """Kalibrator per sudut: satu kuantil untuk tiap kolom dari tiga sudut.

    Dikalibrasi per sudut, bukan satu kuantil bersama. Alasannya: ketiga sudut
    punya tingkat kesulitan yang berbeda - sudut utama paling besar dan paling
    stabil, sudut atas dan bawah bergantung pemilihan cabang. Satu kuantil
    bersama akan melebarkan interval sudut utama demi menutupi sudut yang
    rapuh. Harga yang dibayar: jaminannya berlaku per sudut secara terpisah,
    BUKAN serentak untuk ketiganya. Cakupan serentak akan lebih rendah, dan
    `cakupan_serentak` melaporkannya apa adanya.
    """

    def __init__(self, alpha: float = 0.05, ternormalisasi: bool = True):
        self.alpha = float(alpha)
        self.ternormalisasi = bool(ternormalisasi)
        self.q: np.ndarray | None = None
        self.n_kalibrasi = 0

    def fit(self, acuan: np.ndarray, prediksi: np.ndarray,
            sigma: np.ndarray | None = None) -> "ConformalSudut":
        acuan = np.asarray(acuan, np.float64)
        prediksi = np.asarray(prediksi, np.float64)
        if acuan.shape != prediksi.shape or acuan.ndim != 2:
            raise ValueError("butuh (N, 3) sebangun")
        sig = sigma if self.ternormalisasi else None
        if self.ternormalisasi and sigma is None:
            raise ValueError("mode ternormalisasi butuh sigma")
        skor = skor_ternormalisasi(acuan, prediksi, sig)
        self.q = np.array([kuantil_conformal(skor[:, j], self.alpha)
                           for j in range(acuan.shape[1])])
        self.n_kalibrasi = acuan.shape[0]
        return self

    def interval(self, prediksi: np.ndarray,
                 sigma: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.q is None:
            raise RuntimeError("belum di-fit")
        prediksi = np.asarray(prediksi, np.float64)
        if self.ternormalisasi:
            if sigma is None:
                raise ValueError("mode ternormalisasi butuh sigma")
            lebar_setengah = self.q[None, :] * np.asarray(sigma, np.float64)
        else:
            lebar_setengah = np.broadcast_to(self.q[None, :], prediksi.shape)
        return prediksi - lebar_setengah, prediksi + lebar_setengah


def picp(acuan: np.ndarray, bawah: np.ndarray, atas: np.ndarray) -> np.ndarray:
    """Prediction Interval Coverage Probability per sudut, pecahan 0..1."""
    a = np.asarray(acuan, np.float64)
    return ((a >= np.asarray(bawah)) & (a <= np.asarray(atas))).mean(axis=0)


def cakupan_serentak(acuan: np.ndarray, bawah: np.ndarray,
                     atas: np.ndarray) -> float:
    """Proporsi citra yang KETIGA sudutnya tercakup sekaligus."""
    a = np.asarray(acuan, np.float64)
    return float(((a >= np.asarray(bawah)) & (a <= np.asarray(atas)))
                 .all(axis=1).mean())


def mpiw(bawah: np.ndarray, atas: np.ndarray) -> np.ndarray:
    """Mean Prediction Interval Width per sudut, dalam derajat."""
    return (np.asarray(atas, np.float64) - np.asarray(bawah, np.float64)).mean(axis=0)


def galat_baku_cakupan(n_uji: int, alpha: float) -> float:
    """Simpangan baku cakupan empiris semata karena ukuran set uji.

    Dengan n = 50 dan alpha = 0,05, angkanya sekitar 3,1 titik persen. Artinya
    cakupan terukur 0,92 dan 0,98 keduanya sejalan dengan target 0,95, dan
    menafsirkan selisih sekecil itu sebagai bukti mis-kalibrasi adalah salah.
    Fungsi ini ada supaya angka itu selalu dilaporkan berdampingan.
    """
    return math.sqrt(alpha * (1.0 - alpha) / max(n_uji, 1))


def _self_test() -> None:
    """Kalibrasi harus mengenai target pada data sintetis yang terkendali."""
    rng = np.random.default_rng(3)
    # n_kal besar disengaja: cakupan conformal berfluktuasi dengan sd sekitar
    # sqrt(alpha(1-alpha)/n_kal) semata karena penarikan set kalibrasi, jadi uji
    # diri dengan n_kal kecil akan gagal secara acak tanpa ada yang rusak.
    n_kal, n_uji = 20000, 20000

    # Heteroskedastik sungguhan: sigma benar diketahui dan bervariasi 10x.
    def buat(n):
        sig = rng.uniform(0.5, 5.0, size=(n, 3))
        pred = rng.normal(0, 10, size=(n, 3))
        acuan = pred + rng.standard_normal((n, 3)) * sig
        return acuan, pred, sig

    kal, uji = buat(n_kal), buat(n_uji)

    for alpha in (0.10, 0.05):
        c = ConformalSudut(alpha).fit(*kal)
        lo, hi = c.interval(uji[1], uji[2])
        cov = picp(uji[0], lo, hi)
        target = 1.0 - alpha
        assert np.all(np.abs(cov - target) < 0.01), (alpha, cov)
        # Faktor q mendekati z Gaussian karena sigma benar memang Gaussian.
        z = {0.10: 1.645, 0.05: 1.960}[alpha]
        assert np.all(np.abs(c.q - z) < 0.1), (alpha, c.q)

        # Versi mutlak harus mencapai cakupan serupa dengan interval LEBIH
        # LEBAR, karena ia tidak boleh menyesuaikan diri per citra.
        m = ConformalSudut(alpha, ternormalisasi=False).fit(kal[0], kal[1])
        lo_m, hi_m = m.interval(uji[1])
        assert np.all(np.abs(picp(uji[0], lo_m, hi_m) - target) < 0.01)
        assert np.all(mpiw(lo, hi) < mpiw(lo_m, hi_m)), (mpiw(lo, hi),
                                                         mpiw(lo_m, hi_m))

    # Kalibrasi terlalu kecil untuk tingkat yang diminta -> inf, bukan diam.
    assert kuantil_conformal(np.arange(10.0), 0.01) == float("inf")

    print("uji diri conformal.py: LULUS (alpha 0,10 dan 0,05)")
    print("  galat baku cakupan pada n_uji=50: %.3f (alpha 0,05)"
          % galat_baku_cakupan(50, 0.05))


if __name__ == "__main__":
    _self_test()
