"""Konversi landmark 68 titik -> tiga sudut Cobb.

Implementasi mengikuti kode evaluasi resmi AASCE MICCAI 2019
(`cobb_evaluate.py`, keterangan di berkas aslinya: "transfered from matlab
version of the MICCAI challenge"). Kode di sini ditulis ulang tanpa
ketergantungan pada OpenCV untuk menggambar, tetapi urutan operasi
aritmetikanya dipertahankan supaya hasilnya sebanding.

Rujukan format masukan: docs/landmark-format.md
Rujukan definisi metrik: docs/kb-skoliosis-cobb-angle.md Sec. 3
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- konstanta
N_VERTEBRA = 17
N_POINTS = N_VERTEBRA * 4  # 68

# Urutan keempat sudut dalam satu vertebra. Lihat docs/landmark-format.md
# jebakan 3 -- kedua sumber TIDAK memakai urutan yang sama.
ORDER_AASCE = ("kiri-atas", "kanan-atas", "kiri-bawah", "kanan-bawah")
ORDER_KORDON = ("kiri-atas", "kanan-atas", "kanan-bawah", "kiri-bawah")


# ------------------------------------------------------------------ masukan
def reorder_kordon_to_aasce(pts: np.ndarray) -> np.ndarray:
    """Tukar titik ke-3 dan ke-4 tiap vertebra (XML Kordon -> tata AASCE).

    Ini WAJIB sebelum `cobb_angles`. Tanpa penukaran, rumus titik-tengah di
    bawah menghitung tengah kedua diagonal, yang keduanya adalah titik pusat
    vertebra -- vektornya jadi mendekati nol dan sudutnya sampah, tanpa error.
    """
    pts = np.asarray(pts, np.float64).reshape(-1, 4, 2)
    return pts[:, [0, 1, 3, 2], :].reshape(-1, 2)


def denormalize(row136: np.ndarray, width: int, height: int) -> np.ndarray:
    """Baris 136 nilai `landmarks.csv` -> array (68, 2) dalam piksel.

    Tata letak: kolom 1..68 = seluruh x (dinormalisasi terhadap LEBAR),
    kolom 69..136 = seluruh y (dinormalisasi terhadap TINGGI). BUKAN
    berselang-seling. Lihat docs/landmark-format.md jebakan 1 dan 2.
    """
    row = np.asarray(row136, np.float64).ravel()
    if row.size != 2 * N_POINTS:
        raise ValueError("butuh %d nilai, dapat %d" % (2 * N_POINTS, row.size))
    return np.stack([row[:N_POINTS] * width, row[N_POINTS:] * height], axis=1)


# ---------------------------------------------------------------- geometri
def is_s_curve(mid_p_v: np.ndarray) -> bool:
    """Deteksi kurva bentuk S, mengikuti `is_S` pada kode resmi.

    Uji tanda: tiap vertebra diperiksa berada di sisi mana dari garis yang
    menghubungkan vertebra teratas dan terbawah. Kalau semuanya sesisi,
    kurvanya C; kalau ada yang berseberangan, kurvanya S.
    """
    num = mid_p_v.shape[0]
    dy = mid_p_v[0, 1] - mid_p_v[num - 1, 1]
    dx = mid_p_v[0, 0] - mid_p_v[num - 1, 0]
    # Kode resmi membagi langsung tanpa penjagaan. Penyebut nol mungkin terjadi
    # pada anotasi rusak; kembalikan False dan biarkan pemanggil menandainya.
    if dy == 0 or dx == 0:
        return False
    term1 = (mid_p_v[: num - 2, 1] - mid_p_v[num - 1, 1]) / dy
    term2 = (mid_p_v[: num - 2, 0] - mid_p_v[num - 1, 0]) / dx
    ll = (term1 - term2).astype(np.float32)[:, None]
    ll_pair = ll @ ll.T
    return bool(abs(ll_pair.sum() - np.abs(ll_pair).sum()) >= 1e-4)


def cobb_angles(pts: np.ndarray, image_height: float) -> dict:
    """Hitung tiga sudut Cobb dari 68 landmark berurutan tata AASCE.

    Parameter
    ---------
    pts : (68, 2) koordinat PIKSEL. Jangan pakai koordinat ternormalisasi:
        x dan y dinormalisasi terhadap sumbu berbeda, sehingga sudut yang
        dihitung di ruang ternormalisasi salah (docs/landmark-format.md
        jebakan 2, knowledge base Sec. 5).
    image_height : tinggi citra dalam piksel. Dipakai kode resmi untuk
        memutuskan di paruh mana kurva utama berada.

    Kembalian
    ---------
    dict dengan kunci:
        main   : sudut terbesar (kode resmi: cobb_angle1)
        upper  : sudut di atas kurva utama (cobb_angle2)
        lower  : sudut di bawah kurva utama (cobb_angle3)
        is_s   : bool, kurva terdeteksi bentuk S
        branch : cabang logika yang terpakai, untuk penelusuran
        apex   : (idx_atas, idx_bawah) vertebra pembentuk sudut utama
        mid_p  : (34, 2) titik tengah sisi kiri/kanan tiap vertebra

    Nama `main/upper/lower` sengaja netral. Pemetaan ke PT/MT/TL adalah
    penafsiran terpisah -- lihat scripts/explore_data.py.
    """
    pts = np.asarray(pts, np.float64)
    if pts.shape != (N_POINTS, 2):
        raise ValueError("butuh bentuk (68, 2), dapat %s" % (pts.shape,))
    vnum = N_POINTS // 4 - 1  # 16

    # Titik tengah tepi atas dan tepi bawah tiap vertebra (34 x 2).
    mid_p_v = (pts[0::2, :] + pts[1::2, :]) / 2

    # Titik tengah sisi KIRI dan sisi KANAN tiap vertebra (34 x 2).
    # Bergantung pada urutan (kiri-atas, kanan-atas, kiri-bawah, kanan-bawah).
    quad = pts.reshape(N_VERTEBRA, 4, 2)
    left_mid = (quad[:, 0, :] + quad[:, 2, :]) / 2
    right_mid = (quad[:, 1, :] + quad[:, 3, :]) / 2
    mid_p = np.empty((2 * N_VERTEBRA, 2), np.float64)
    mid_p[0::2] = left_mid
    mid_p[1::2] = right_mid

    # Vektor sumbu mendatar tiap vertebra; sudut Cobb = sudut antar dua vektor.
    vec_m = right_mid - left_mid  # 17 x 2
    dot_v = vec_m @ vec_m.T
    mod = np.sqrt((vec_m ** 2).sum(axis=1))[:, None]
    mod_v = mod @ mod.T
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.clip(np.nan_to_num(dot_v / mod_v, nan=1.0), 0.0, 1.0)
    angles = np.arccos(cosine)  # radian, 17 x 17

    pos1 = np.argmax(angles, axis=1)
    maxt = np.amax(angles, axis=1)
    pos2 = int(np.argmax(maxt))
    deg = 180.0 / np.pi
    angle_main = float(maxt[pos2] * deg)

    # Ketiga cabang dihitung semuanya, bukan hanya yang terpilih. Cabang yang
    # tidak terpilih dipakai untuk mengukur seberapa rapuh pilihan ini --
    # lihat catatan "kriteria cabang" di bawah.
    alt = {
        "C": (float(angles[0, pos2] * deg),
              float(angles[vnum, pos1[pos2]] * deg)),
        "S-atas": (float(np.max(angles[pos2, : pos2 + 1]) * deg),
                   float(np.max(angles[pos1[pos2], pos1[pos2]: vnum + 1]) * deg)),
    }
    seg2 = angles[pos2, : pos2 + 1]
    pos1_1 = int(np.argmax(seg2))
    alt["S-bawah"] = (float(np.max(seg2) * deg),
                      float(np.max(angles[pos1_1, : pos1_1 + 1]) * deg))

    # Kriteria pemilihan cabang pada kode resmi:
    #   (y_apex_atas + y_apex_bawah) < tinggi_citra
    # Karena y berskala dengan tinggi citra, tinggi saling meniadakan; jadi
    # kriterianya sebenarnya rasio tak berdimensi terhadap ambang 1,0.
    # PERINGATAN: ini ambang tajam. Citra yang rasionya dekat 1,0 dapat
    # berpindah cabang hanya karena pergeseran landmark yang sangat kecil,
    # dan sudut ketiga bisa melompat puluhan derajat. Lihat
    # docs/kb-skoliosis-cobb-angle.md Sec. 3.1.
    crit = float(mid_p_v[pos2 * 2, 1] + mid_p_v[pos1[pos2] * 2, 1]) / image_height

    flag_s = is_s_curve(mid_p_v)
    branch = "C" if not flag_s else ("S-atas" if crit < 1.0 else "S-bawah")
    angle_upper, angle_lower = alt[branch]

    return {
        "main": angle_main,
        "upper": angle_upper,
        "lower": angle_lower,
        "is_s": bool(flag_s),
        "branch": branch,
        "crit": crit,
        "alt": alt,
        "apex": (pos2, int(pos1[pos2])),
        "mid_p": mid_p,
    }


# ------------------------------------------------------------------ uji diri
def _self_test() -> None:
    """Sifat-sifat yang harus benar tanpa perlu data (knowledge base Sec. 9)."""
    rng = np.random.default_rng(0)

    # 1. Tumpukan vertebra lurus sempurna -> semua sudut nol.
    lurus = []
    for i in range(N_VERTEBRA):
        y = 100.0 * i
        lurus += [[100, y], [200, y], [100, y + 60], [200, y + 60]]
    r = cobb_angles(np.array(lurus, float), 1800.0)
    assert r["main"] < 1e-9, r["main"]
    assert not r["is_s"]

    # 2. Memutar SELURUH tulang belakang tidak boleh mengubah sudut Cobb:
    #    sudut Cobb adalah sudut ANTAR vertebra, bukan terhadap sumbu citra.
    miring = []
    for i in range(N_VERTEBRA):
        t = np.deg2rad(3.0 * i)  # tiap vertebra memutar sedikit
        c, s = np.cos(t), np.sin(t)
        for dx, dy in ((-50, -30), (50, -30), (-50, 30), (50, 30)):
            miring.append([300 + c * dx - s * dy, 100.0 * i + s * dx + c * dy])
    miring = np.array(miring, float)
    a0 = cobb_angles(miring, 1800.0)["main"]
    th = np.deg2rad(20.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    a1 = cobb_angles(miring @ rot.T, 1800.0)["main"]
    assert abs(a0 - a1) < 1e-6, (a0, a1)
    # Beda kemiringan vertebra pertama vs terakhir = 3 deg x 16 = 48 deg.
    assert abs(a0 - 48.0) < 1e-6, a0

    # 3. Penukaran urutan sudut (Kordon <-> AASCE) bersifat involutif.
    acak = rng.normal(size=(N_POINTS, 2))
    assert np.allclose(reorder_kordon_to_aasce(reorder_kordon_to_aasce(acak)), acak)

    # 4. Memakai urutan Kordon tanpa penukaran merusak hasil secara diam-diam.
    salah = cobb_angles(reorder_kordon_to_aasce(miring), 1800.0)["main"]
    assert abs(salah - a0) > 1.0, (salah, a0)

    print("uji diri cobb.py: LULUS (4 uji)")


if __name__ == "__main__":
    _self_test()
