"""T7 - metrik untuk menilai ketidakpastian, bukan hanya akurasi.

Empat pertanyaan yang dijawab modul ini, masing-masing dengan satu angka:

1. Apakah intervalnya benar?        -> cakupan (ada di `conformal.py`)
2. Apakah intervalnya berguna?      -> lebar (MPIW) dan galat kalibrasi
3. Apakah ketidakpastiannya tahu
   citra mana yang sulit?           -> korelasi peringkat Spearman
4. Apakah ia berguna justru di
   tempat keputusannya berubah?     -> metrik subset dekat-ambang

Butir 3 dan 4 perlu dipisah. Korelasi peringkat yang tinggi atas seluruh set
uji masih bisa tidak berarti apa-apa secara klinis: kalau yang membuatnya
tinggi hanyalah beberapa citra sangat buruk yang jelas-jelas rusak, model itu
belum menolong klinisi pada citra yang keputusannya genting. Butir 4 menguji
tepat kasus genting itu.

Ambang yang dipakai untuk butir 4 adalah ambang keputusan SOSORT/klinis pada
sudut utama: 10 derajat (batas diagnosis skoliosis), 25 derajat (pertimbangan
brace), dan 45 derajat (pertimbangan bedah). Nilai ambang ini berasal dari
pedoman yang dikutip di naskah, bukan dipilih dari data ini.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from src.uncertainty.conformal import ConformalSudut, mpiw, picp

# Ambang keputusan klinis pada sudut utama, derajat. Rujukan di naskah
# Section I; JANGAN disetel dari data.
AMBANG_KLINIS = (10.0, 25.0, 45.0)
LEBAR_PITA = 5.0        # +- berapa derajat di sekitar ambang dihitung genting


def korelasi_peringkat(skor_ketidakpastian: np.ndarray,
                       galat: np.ndarray) -> dict:
    """Spearman antara ketidakpastian dugaan dan galat yang benar-benar terjadi.

    Dipakai peringkat, bukan Pearson, karena yang dibutuhkan hanyalah URUTAN:
    untuk penandaan klinis, pertanyaannya "citra mana yang paling perlu dilihat
    manusia", bukan "berapa derajat galatnya".
    """
    s = np.asarray(skor_ketidakpastian, np.float64).ravel()
    g = np.asarray(galat, np.float64).ravel()
    r = spearmanr(s, g)
    return {"spearman": float(r.statistic), "p": float(r.pvalue), "n": int(s.size)}


def kurva_kalibrasi(acuan_kal: np.ndarray, pred_kal: np.ndarray,
                    sigma_kal: np.ndarray, acuan_uji: np.ndarray,
                    pred_uji: np.ndarray, sigma_uji: np.ndarray,
                    tingkat=np.arange(0.50, 0.991, 0.05),
                    ternormalisasi: bool = True) -> dict:
    """Cakupan empiris terhadap cakupan nominal pada rentang tingkat.

    Galat kalibrasi yang dikembalikan adalah rerata |empiris - nominal| atas
    seluruh tingkat dan ketiga sudut. Perlu diingat saat membacanya: dengan 50
    citra uji, satu citra bernilai 2 titik persen, sehingga galat kalibrasi di
    bawah sekitar 0,03 tidak dapat dibedakan dari nol.
    """
    nominal, empiris = [], []
    for t in tingkat:
        c = ConformalSudut(1.0 - float(t), ternormalisasi=ternormalisasi)
        c.fit(acuan_kal, pred_kal, sigma_kal if ternormalisasi else None)
        lo, hi = c.interval(pred_uji, sigma_uji if ternormalisasi else None)
        nominal.append(float(t))
        empiris.append(picp(acuan_uji, lo, hi).tolist())
    emp = np.array(empiris)                       # (n_tingkat, 3)
    nom = np.array(nominal)[:, None]
    return {"nominal": nominal, "empiris": emp.tolist(),
            "galat_kalibrasi": float(np.abs(emp - nom).mean()),
            "galat_kalibrasi_per_sudut": np.abs(emp - nom).mean(axis=0).tolist()}


def subset_dekat_ambang(acuan_utama: np.ndarray,
                        ambang=AMBANG_KLINIS,
                        pita: float = LEBAR_PITA) -> dict[str, np.ndarray]:
    """Masker boolean untuk citra yang sudut acuannya dekat ambang keputusan.

    Keanggotaan ditentukan oleh sudut ACUAN, bukan sudut prediksi. Memakai
    prediksi akan membuat subset ini bergantung pada model yang sedang dinilai,
    sehingga dua model dinilai pada himpunan citra yang berbeda.
    """
    a = np.asarray(acuan_utama, np.float64).ravel()
    masker = {}
    gabungan = np.zeros(a.shape, bool)
    for t in ambang:
        m = np.abs(a - t) <= pita
        masker["ambang_%g" % t] = m
        gabungan |= m
    masker["gabungan"] = gabungan
    masker["jauh"] = ~gabungan
    return masker


def metrik_subset(acuan: np.ndarray, pred: np.ndarray, sigma: np.ndarray,
                  bawah: np.ndarray, atas: np.ndarray,
                  masker: np.ndarray) -> dict:
    """Akurasi, cakupan, dan lebar pada satu subset citra."""
    n = int(masker.sum())
    if n == 0:
        return {"n": 0}
    a, p = acuan[masker], pred[masker]
    lo, hi = bawah[masker], atas[masker]
    return {"n": n,
            "mae_utama": float(np.abs(a[:, 0] - p[:, 0]).mean()),
            "mae_gabungan": float(np.abs(a - p).mean()),
            "picp": picp(a, lo, hi).tolist(),
            "mpiw": mpiw(lo, hi).tolist(),
            "sigma_rerata": float(np.asarray(sigma)[masker].mean())}


def kategori_sosort(sudut: np.ndarray, ambang=AMBANG_KLINIS) -> np.ndarray:
    """Indeks kategori keparahan: 0 di bawah ambang pertama, dan seterusnya."""
    return np.digitize(np.asarray(sudut, np.float64).ravel(), ambang)


def tertangkap_oleh_interval(acuan_utama: np.ndarray, bawah_utama: np.ndarray,
                             atas_utama: np.ndarray,
                             pred_utama: np.ndarray) -> dict:
    """Simulasi pembacaan klinis: berapa salah kategori yang ditandai interval.

    Prosedur yang disimulasikan: titik prediksi menentukan kategori, dan citra
    DITANDAI untuk diperiksa manusia bila intervalnya melintasi salah satu
    ambang keputusan - artinya data tidak cukup untuk memutuskan kategori.

    Angka yang dilaporkan:
        frac_ditandai         beban kerja tambahan yang diminta
        salah_kategori        banyak citra yang kategorinya salah
        salah_tertangkap      di antaranya, yang berhasil ditandai
        sensitivitas_tanda    salah_tertangkap / salah_kategori

    Ini SIMULASI RETROSPEKTIF pada 50 citra, bukan validasi klinis. Tidak ada
    klinisi yang terlibat, tidak ada hasil pasien yang diamati, dan 50 citra
    jauh di bawah ukuran yang diperlukan untuk kesimpulan klinis apa pun.
    """
    a = np.asarray(acuan_utama, np.float64).ravel()
    p = np.asarray(pred_utama, np.float64).ravel()
    lo = np.asarray(bawah_utama, np.float64).ravel()
    hi = np.asarray(atas_utama, np.float64).ravel()

    melintas = np.zeros(a.shape, bool)
    for t in AMBANG_KLINIS:
        melintas |= (lo < t) & (hi > t)
    salah = kategori_sosort(p) != kategori_sosort(a)
    n_salah = int(salah.sum())
    return {"frac_ditandai": float(melintas.mean()),
            "salah_kategori": n_salah,
            "salah_tertangkap": int((salah & melintas).sum()),
            "sensitivitas_tanda": (float((salah & melintas).sum() / n_salah)
                                   if n_salah else None),
            "n": int(a.size)}


def _self_test() -> None:
    rng = np.random.default_rng(11)

    # Korelasi peringkat: sigma yang memang sebanding galat harus mendekati 1.
    g = rng.uniform(1, 20, 200)
    assert korelasi_peringkat(g * 2.0, g)["spearman"] > 0.999
    assert abs(korelasi_peringkat(rng.permutation(g), g)["spearman"]) < 0.3

    # Subset dekat-ambang: keanggotaan harus persis sesuai definisi pita.
    sudut = np.array([5.0, 9.0, 10.0, 12.0, 25.0, 31.0, 44.0, 60.0])
    m = subset_dekat_ambang(sudut)
    # 5,0 derajat berjarak tepat 5,0 dari ambang 10 -> masuk, karena pitanya
    # tertutup (<=). Batas tertutup dipilih supaya tidak ada citra yang jatuh
    # di sela antara "genting" dan "jauh".
    assert m["ambang_10"].tolist() == [True, True, True, True, False, False,
                                       False, False]
    assert m["gabungan"].sum() == 6, m["gabungan"]
    assert (m["gabungan"] | m["jauh"]).all()

    # Kategori SOSORT pada ambang: nilai tepat di ambang masuk kategori atas.
    assert kategori_sosort(np.array([9.9, 10.0, 25.0, 45.0])).tolist() == [0, 1, 2, 3]

    # Penandaan: interval yang melintasi ambang wajib tertandai.
    a = np.array([9.0, 30.0])
    p = np.array([11.0, 30.0])
    r = tertangkap_oleh_interval(a, np.array([8.0, 29.0]),
                                 np.array([14.0, 31.0]), p)
    assert r["salah_kategori"] == 1 and r["salah_tertangkap"] == 1
    assert r["frac_ditandai"] == 0.5

    print("uji diri uq.py: LULUS (4 uji)")


if __name__ == "__main__":
    _self_test()
