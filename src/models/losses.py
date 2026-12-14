"""Fungsi rugi: NLL Gaussian heteroskedastik untuk regresi koordinat.

Bentuk yang dipakai, per koordinat, mengikuti Persamaan NLL pada Section II:

    L = 0.5 * [ log sigma^2 + (y - mu)^2 / sigma^2 ]

Suku konstanta 0.5*log(2*pi) dibuang karena tidak mempengaruhi gradien. Yang
diprediksi jaringan adalah log sigma^2, bukan sigma^2, supaya keluarannya bebas
tanda dan eksponensialnya selalu positif tanpa perlu penjagaan.

Dua pengamanan yang disengaja:

1. `log_var` dijepit ke [-10, 4]. Tanpa jepitan ini, satu koordinat yang
   kebetulan terprediksi sangat tepat pada awal pelatihan dapat menarik
   log_var turun tanpa batas: sukunya menuju minus tak hingga dan rugi
   seluruh batch dikuasai satu titik.

   PERINGATAN tentang batas ATAS (temuan A5 tinjauan 1 Nov 2026). Alasan di
   atas hanya membenarkan batas BAWAH. Batas atas 4.0 berarti sigma <=
   exp(2) = 7,39 piksel kanvas, sementara sigma yang benar-benar diprediksi
   mencapai 581 piksel dan sigma RERATA dua dari lima seed sudah melampaui
   plafon itu. Di atas plafon, gradien terhadap log_var PERSIS NOL: varians
   koordinat tersulit tidak pernah terlatih. Lebih buruk lagi, inferensi
   memakai nilai MENTAH tanpa jepitan (`train_hetero.py` dan
   `eval_uncertainty.py` menghitung exp(0.5*log_var) langsung), jadi
   koordinat yang paling tidak pasti justru yang varians-nya paling tidak
   terlatih. Itu cara memproduksi "ketidakpastian tidak memeringkat galat"
   secara artifisial.

   KOREKSI 2026-11-02, dan ini membalik dugaan di atas. `log_var` bersatuan
   TERNORMALISASI kanvas, bukan piksel. Jadi plafon 4.0 berarti sigma <=
   exp(2) = 7,39 dalam satuan ternormalisasi, yaitu 7566 PIKSEL kanvas pada
   sumbu y -- bukan 7,39 piksel. Diukur pada kelima bobot lengan dasar,
   plafon itu mengikat pada 0,0% koordinat: ia TIDAK PERNAH aktif, dan
   melebarkannya ke 14 memang tidak mengubah apa pun (lima seed, MAE 6,59
   -> 7,06, spearman tetap 0,27).

   Yang benar-benar mengikat adalah BATAS BAWAH. Lantai -10.0 berarti sigma
   >= 6,90 piksel kanvas, dan log_var yang diprediksi berdesakan tepat di
   atasnya: median -8,3 sampai -9,6 pada kelima seed, dengan 35,9% koordinat
   di bawah lantai pada seed 0 (lalu 6,8%, 4,6%, 0,0%, 0,0%). Di bawah
   lantai gradiennya nol, sementara inferensi memakai nilai mentah -- persis
   patologi yang dijelaskan di atas, hanya di ujung yang berlawanan.

   Karena itu KEDUA batas kini dapat disetel per jalan
   (`train_hetero.py --log-var-min` dan `--log-var-maks`). Nilai bawaan
   dibiarkan apa adanya supaya hasil lama tetap dapat direproduksi.
2. Pelatihan dimulai dengan pemanasan MSE (`bobot_nll=0`). NLL memberi jalan
   keluar yang murah: menaikkan varians menurunkan rugi tanpa memperbaiki
   rerata. Kalau rerata belum masuk akal, jaringan akan menempuh jalan itu
   dan berhenti belajar lokalisasi. Pemanasan memaksa rerata dibenahi lebih
   dulu, baru varians dibiarkan menyesuaikan diri.

Dengan varians DITAHAN TETAP, suku pertama menjadi konstanta dan suku kedua
menjadi MSE berskala. Itulah alasan T3 memakai MSE: selisih T3 dan T4 murni
berasal dari kepala ketidakpastian, bukan dari penggantian fungsi rugi.
"""
from __future__ import annotations

import torch
import torch.nn as nn

LOG_VAR_MIN = -10.0
LOG_VAR_MAKS = 4.0


def nll_gaussian(rerata: torch.Tensor, log_var: torch.Tensor,
                 target: torch.Tensor,
                 log_var_maks: float = LOG_VAR_MAKS,
                 log_var_min: float = LOG_VAR_MIN) -> torch.Tensor:
    """NLL Gaussian diagonal, dirata-ratakan atas batch dan koordinat."""
    log_var = log_var.clamp(log_var_min, log_var_maks)
    galat2 = (target - rerata) ** 2
    return 0.5 * (log_var + galat2 * torch.exp(-log_var)).mean()


def rugi_t4(keluar: dict, target: torch.Tensor,
            bobot_nll: float = 1.0,
            log_var_maks: float = LOG_VAR_MAKS,
            log_var_min: float = LOG_VAR_MIN) -> torch.Tensor:
    """Rugi T4: MSE saat pemanasan (`bobot_nll=0`), NLL setelahnya.

    Peralihannya tajam, bukan berangsur. Alasannya keterlacakan: epoch
    peralihan tercatat satu angka di JSON hasil, sehingga kurva rugi yang
    melompat di epoch itu dapat dijelaskan, bukan ditebak.
    """
    if bobot_nll <= 0.0:
        return nn.functional.mse_loss(keluar["titik"], target)
    return nll_gaussian(keluar["titik"], keluar["log_var"], target,
                        log_var_maks, log_var_min)


def target_heatmap(titik: torch.Tensor, H: int, W: int,
                   sigma_petak: float = 2.0) -> torch.Tensor:
    """Peta panas target: Gaussian di tiap landmark, dinormalkan jumlah 1.

    `titik` koordinat TERNORMALISASI [0,1] bentuk (B, K, 2) dengan urutan
    (x, y). Keluaran (B, K, H, W).

    `sigma_petak` dinyatakan dalam satuan PETAK peta panas, bukan piksel
    kanvas, supaya lebar targetnya tidak berubah ketika resolusi peta diubah.
    """
    b, k, _ = titik.shape
    dev, dt = titik.device, titik.dtype
    gy = (torch.arange(H, device=dev, dtype=dt) + 0.5) / H
    gx = (torch.arange(W, device=dev, dtype=dt) + 0.5) / W
    sy, sx = sigma_petak / H, sigma_petak / W
    dy = (gy.view(1, 1, H) - titik[..., 1:2]) / sy
    dx = (gx.view(1, 1, W) - titik[..., 0:1]) / sx
    t = torch.exp(-0.5 * (dy.pow(2).unsqueeze(-1) + dx.pow(2).unsqueeze(-2)))
    return t / t.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def rugi_heatmap(peta: torch.Tensor, target: torch.Tensor,
                 log_suhu: torch.Tensor,
                 sigma_petak: float = 2.0) -> torch.Tensor:
    """Entropi silang antara peta panas dugaan dan target Gaussian.

    Mengapa ini ada (temuan A6). Kepala heatmap dilatih lewat soft-argmax saja
    tidak mau bergerak: peta panas awal nyaris seragam atas 128 x 48 = 6144
    petak, jadi tiap petak berpeluang 1/6144 dan gradien pusat massa terhadap
    logit sebanding dengan peluang itu -- praktis nol. Uji asap 3 epoch
    berhenti di MAE 50 derajat karenanya.

    Entropi silang terhadap target Gaussian memberi gradien LANGSUNG ke tiap
    petak, bukan lewat satu pusat massa, sehingga peta panasnya terbentuk
    dalam beberapa epoch. Sesudah terbentuk, pelatihan beralih ke NLL atas
    koordinat soft-argmax, yang itulah yang benar-benar ingin dioptimalkan.
    """
    b, k, H, W = peta.shape
    logp = torch.log_softmax((peta * torch.exp(log_suhu)).flatten(2), dim=-1)
    t = target_heatmap(target, H, W, sigma_petak).flatten(2)
    return -(t * logp).sum(-1).mean()
