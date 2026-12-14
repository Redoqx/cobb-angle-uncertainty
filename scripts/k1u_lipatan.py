"""K1u -- lipatan latih ulang menurut komponen audit (amandemen: docs/k1u-amandemen-latih-ulang.md).

    conda run -n skoliosis python scripts/k1u_lipatan.py
Kelompok = komponen terhubung nomor berkas + tautan citra >= 12 inlier (results/k1-duplikat.json),
ambang paling konservatif dari audit. Algoritme pembagian sama dengan k1_lipatan.py. Validasi
penghentian dini = komponen utuh dari lipatan latih (sekitar 10% citra), sehingga latih, validasi,
kalibrasi, dan uji tidak berbagi komponen. Keluaran configs/split-k1u/split-k{0..4}.yaml (nama saja).
"""
from __future__ import annotations
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scripts.k1_sensitivitas import gabung  # noqa: E402
from scripts.train_baseline import PORSI_VALIDASI  # noqa: E402
from src.data.dataset import DIR_TXT  # noqa: E402

AMBANG = 12


def main() -> None:
    nama = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
    sudut = np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")
    utama, mustahil = sudut[:, 0], sudut.max(1) > 90.0
    G = gabung(AMBANG)
    g = {}
    for i, n in enumerate(nama):
        g.setdefault(G[n], []).append(i)
    rng = np.random.default_rng(20261206)
    kunci = sorted(g, key=lambda k: (-len(g[k]), rng.random()))
    isi = [[] for _ in range(5)]
    target = utama.mean()
    for k in kunci:
        m = utama[g[k]].mean() - target

        def nilai(f):
            rata = utama[isi[f]].mean() - target if isi[f] else 0.0
            return (len(isi[f]), abs(rata * len(isi[f]) + m * len(g[k])))
        f = min(range(5), key=nilai)
        isi[f] += g[k]
    ke = AKAR / "configs" / "split-k1u"
    ke.mkdir(parents=True, exist_ok=True)
    (ke / "kelompok.yaml").write_text(yaml.safe_dump({n: G[n] for n in nama}, allow_unicode=True))
    for f in range(5):
        uji, kal = isi[f], isi[(f + 1) % 5]
        latih = [i for h in range(5) if h not in (f, (f + 1) % 5) for i in isi[h]]
        # validasi: komponen utuh dari latih, diacak tetap per lipatan, sampai ~10% citra latih
        kom = list(np.random.default_rng([20261206, f]).permutation(sorted({G[nama[i]] for i in latih})))
        val_k, n_val = set(), 0
        for k in kom:
            if n_val >= round(PORSI_VALIDASI * len(latih)):
                break
            val_k.add(k); n_val += len(g[k])
        val = [i for i in latih if G[nama[i]] in val_k]
        S = lambda ix: {G[nama[i]] for i in ix}  # noqa: E731
        lat_murni = [i for i in latih if i not in set(val)]
        bagian = (lat_murni, val, kal, uji)
        for a in range(4):
            for b in range(a + 1, 4):
                assert not (S(bagian[a]) & S(bagian[b])), (f, a, b)
        d = {"latih": [nama[i] for i in latih],
             "validasi": [nama[i] for i in val],
             "kalibrasi": [nama[i] for i in kal if not mustahil[i]],
             "uji": [nama[i] for i in uji if not mustahil[i]]}
        (ke / ("split-k%d.yaml" % f)).write_text(yaml.safe_dump(d, allow_unicode=True))
        print("lipatan", f, {k: len(v) for k, v in d.items()}, "rerata sudut uji %.1f" % utama[uji].mean())


if __name__ == "__main__":
    main()
