"""Versi tervektorisasi dari `cobb_angles`: B kumpulan landmark sekali jalan.

Keputusan K8 menetapkan T = 1000 cuplikan Monte Carlo per citra, dan
menjadikan vektorisasi SYARAT, bukan hiasan. Ukuran pada mesin ini (i7-13700HX,
2000 ulangan untuk versi skalar, 20 untuk versi batch):

    skalar, satu panggilan      0,090 ms
    skalar, 1000 cuplikan       89,6 ms
    tervektorisasi, 1000        20,9 ms      (percepatan sekitar 4x)

Percepatannya 4x, bukan dua angka - jujur saja, karena bagian aljabarnya
sudah memakai NumPy sejak versi skalar dan yang hilang hanya overhead
pemanggilan Python. Yang menentukan tetap selisih absolutnya: 21 ms per citra
dapat dianggarkan di samping inferensi jaringan, 90 ms tidak.

Yang harus dijaga: hasilnya wajib identik dengan versi skalar, termasuk
pemilihan cabang. Logika resmi penuh ambang tajam (deteksi S, kriteria
`crit < 1`), jadi "hampir sama" tidak cukup - satu beda cabang dapat
menggeser sudut puluhan derajat. `_self_test()` di bawah membandingkan
keduanya titik demi titik terhadap bentuk acak dan menuntut kecocokan penuh.

Catatan presisi: suku `ll` pada deteksi S dihitung dalam float32, persis
seperti kode resmi. Itu bukan kecerobohan yang diwarisi tanpa pikir; nilai
ambang 1e-4 pada kode resmi dikalibrasi terhadap presisi itu, dan menaikkannya
ke float64 mengubah keputusan C/S pada kasus batas.
"""
from __future__ import annotations

import numpy as np

from src.geometry.cobb import N_POINTS, N_VERTEBRA

VNUM = N_POINTS // 4 - 1          # 16
DEG = 180.0 / np.pi


def _deteksi_s(mid_p_v: np.ndarray) -> np.ndarray:
    """Deteksi kurva S untuk B kumpulan sekaligus. mid_p_v: (B, 34, 2)."""
    b, num = mid_p_v.shape[0], mid_p_v.shape[1]
    dy = mid_p_v[:, 0, 1] - mid_p_v[:, num - 1, 1]
    dx = mid_p_v[:, 0, 0] - mid_p_v[:, num - 1, 0]
    aman = (dy != 0) & (dx != 0)
    dy_a = np.where(aman, dy, 1.0)
    dx_a = np.where(aman, dx, 1.0)

    term1 = (mid_p_v[:, : num - 2, 1] - mid_p_v[:, num - 1, 1:2]) / dy_a[:, None]
    term2 = (mid_p_v[:, : num - 2, 0] - mid_p_v[:, num - 1, 0:1]) / dx_a[:, None]
    ll = (term1 - term2).astype(np.float32)                 # (B, 32)
    pasangan = ll[:, :, None] * ll[:, None, :]              # (B, 32, 32)
    beda = np.abs(pasangan.sum(axis=(1, 2))
                  - np.abs(pasangan).sum(axis=(1, 2)))
    return aman & (beda >= 1e-4)


def _maks_bermasker(a: np.ndarray, masker: np.ndarray) -> np.ndarray:
    """Maksimum baris a (B, 17) hanya pada kolom yang maskernya True."""
    return np.where(masker, a, -np.inf).max(axis=1)


def cobb_angles_batch(pts: np.ndarray, image_height) -> dict:
    """Tiga sudut Cobb untuk B kumpulan landmark.

    Parameter
    ---------
    pts : (B, 68, 2) koordinat PIKSEL, tata AASCE.
    image_height : skalar atau (B,) tinggi citra dalam piksel.

    Kembalian
    ---------
    dict dengan `main`, `upper`, `lower` bertipe (B,) derajat, serta `is_s`,
    `crit`, dan `cabang` (kode bilangan: 0 = C, 1 = S-atas, 2 = S-bawah)
    untuk penelusuran.
    """
    pts = np.asarray(pts, np.float64)
    if pts.ndim != 3 or pts.shape[1:] != (N_POINTS, 2):
        raise ValueError("butuh bentuk (B, 68, 2), dapat %s" % (pts.shape,))
    b = pts.shape[0]
    tinggi = np.broadcast_to(np.asarray(image_height, np.float64).ravel()
                             if np.ndim(image_height) else
                             np.array([image_height], np.float64), (b,))

    mid_p_v = (pts[:, 0::2, :] + pts[:, 1::2, :]) / 2       # (B, 34, 2)
    quad = pts.reshape(b, N_VERTEBRA, 4, 2)
    kiri = (quad[:, :, 0, :] + quad[:, :, 2, :]) / 2
    kanan = (quad[:, :, 1, :] + quad[:, :, 3, :]) / 2

    vec = kanan - kiri                                      # (B, 17, 2)
    dot = vec @ np.swapaxes(vec, 1, 2)                      # (B, 17, 17)
    mod = np.sqrt((vec ** 2).sum(axis=2))                    # (B, 17)
    mod_v = mod[:, :, None] * mod[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.clip(np.nan_to_num(dot / mod_v, nan=1.0), 0.0, 1.0)
    sudut = np.arccos(cosine)                                # radian

    pos1 = np.argmax(sudut, axis=2)                          # (B, 17)
    maxt = np.max(sudut, axis=2)                             # (B, 17)
    pos2 = np.argmax(maxt, axis=1)                           # (B,)
    ib = np.arange(b)
    utama = maxt[ib, pos2] * DEG
    p1 = pos1[ib, pos2]                                      # (B,)

    kolom = np.arange(N_VERTEBRA)[None, :]
    # Cabang C: sudut vertebra teratas dan terbawah terhadap apeksnya.
    c_atas = sudut[ib, 0, pos2] * DEG
    c_bawah = sudut[ib, VNUM, p1] * DEG

    # Cabang S: maksimum pada segmen di atas dan di bawah kurva utama.
    seg_atas = sudut[ib, pos2, :]                            # (B, 17)
    maks_atas = _maks_bermasker(seg_atas, kolom <= pos2[:, None]) * DEG
    s_atas_bawah = _maks_bermasker(sudut[ib, p1, :],
                                   kolom >= p1[:, None]) * DEG

    # Cabang S-bawah: apeks kedua dicari di dalam segmen atas itu sendiri.
    p1_1 = np.argmax(np.where(kolom <= pos2[:, None], seg_atas, -np.inf), axis=1)
    s_bawah_bawah = _maks_bermasker(sudut[ib, p1_1, :],
                                    kolom <= p1_1[:, None]) * DEG

    crit = (mid_p_v[ib, pos2 * 2, 1] + mid_p_v[ib, p1 * 2, 1]) / tinggi
    is_s = _deteksi_s(mid_p_v)
    cabang = np.where(~is_s, 0, np.where(crit < 1.0, 1, 2))

    atas = np.where(cabang == 0, c_atas, maks_atas)
    bawah = np.select([cabang == 0, cabang == 1], [c_bawah, s_atas_bawah],
                      default=s_bawah_bawah)
    return {"main": utama, "upper": atas, "lower": bawah, "is_s": is_s,
            "crit": crit, "cabang": cabang}


# ------------------------------------------------------------------ uji diri
def _self_test() -> None:
    """Kecocokan penuh dengan versi skalar, termasuk pemilihan cabang."""
    import time

    from src.geometry.cobb import cobb_angles

    rng = np.random.default_rng(12345)

    def bentuk(derajat_per_vertebra: float, goyang: float) -> np.ndarray:
        p = []
        for i in range(N_VERTEBRA):
            t = np.deg2rad(derajat_per_vertebra * np.sin(i / 3.0))
            c, s = np.cos(t), np.sin(t)
            for dx, dy in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
                p.append([300 + c * dx - s * dy + rng.normal(0, goyang),
                          100.0 * i + s * dx + c * dy + rng.normal(0, goyang)])
        return np.array(p, np.float64)

    # Rentang bentuk sengaja lebar: lurus, C ringan, S tajam, dan berderau
    # kuat, supaya kedua cabang S benar-benar tersentuh.
    kumpulan, tinggi = [], []
    for kelengkungan in (0.0, 2.0, 6.0, 15.0, 30.0):
        for goyang in (0.0, 2.0, 10.0):
            for _ in range(14):
                kumpulan.append(bentuk(kelengkungan, goyang))
                tinggi.append(1800.0 + rng.uniform(-400, 400))
    pts = np.stack(kumpulan)
    tinggi = np.array(tinggi)

    batch = cobb_angles_batch(pts, tinggi)
    cabang_nama = {0: "C", 1: "S-atas", 2: "S-bawah"}
    terpakai = set()
    for i in range(pts.shape[0]):
        acuan = cobb_angles(pts[i], tinggi[i])
        terpakai.add(acuan["branch"])
        assert acuan["is_s"] == bool(batch["is_s"][i]), i
        assert cabang_nama[int(batch["cabang"][i])] == acuan["branch"], i
        for k in ("main", "upper", "lower"):
            assert abs(acuan[k] - batch[k][i]) < 1e-9, (i, k, acuan[k],
                                                        batch[k][i])
    assert terpakai == {"C", "S-atas", "S-bawah"}, terpakai

    # Kecepatan: inilah alasan modul ini ada, jadi angkanya dicetak.
    besar = np.repeat(pts[:1], 1000, axis=0)
    t0 = time.perf_counter()
    for _ in range(20):
        cobb_angles_batch(besar, 1800.0)
    t_batch = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(2000):
        cobb_angles(pts[0], 1800.0)
    t_skalar = (time.perf_counter() - t0) / 2000 * 1000

    print("uji diri cobb_batch.py: LULUS (%d bentuk, ketiga cabang tersentuh)"
          % pts.shape[0])
    print("  1000 cuplikan: tervektorisasi %.1f ms | skalar %.1f ms "
          "(%.0fx)" % (t_batch, t_skalar * 1000, t_skalar * 1000 / t_batch))


if __name__ == "__main__":
    _self_test()
