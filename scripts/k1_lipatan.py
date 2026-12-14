"""K1 -- lipatan 5-fold berkelompok pasien (protokol: docs/k1-protokol-konfirmatori.md).

    conda run -n skoliosis python scripts/k1_lipatan.py
Keluaran: configs/split-k1/split-k{0..4}.yaml (nama berkas saja, tanpa landmark).
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from src.data.dataset import DIR_TXT  # noqa: E402

POLA = re.compile(r"sunhl-1th-\d\d-\w+-\d{4}-(\d+) ?[A-Za-z]?")


def kelompok(nama: str) -> str:
    m = POLA.match(nama)
    return "n" + m[1] if m else "coronal"


def main() -> None:
    nama = [l.strip() for l in (DIR_TXT / "filenames.csv").read_text().splitlines() if l.strip()]
    sudut = np.loadtxt(DIR_TXT / "angles.csv", delimiter=",")
    utama, mustahil = sudut[:, 0], sudut.max(1) > 90.0
    g = {}
    for i, n in enumerate(nama):
        g.setdefault(kelompok(n), []).append(i)
    rng = np.random.default_rng(20261130)
    # Kelompok terbesar dulu; tiap kelompok masuk lipatan yang paling kurang isi,
    # seri diputus oleh rerata keparahan yang paling jauh dari kelompok itu.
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
    ke = AKAR / "configs" / "split-k1"
    ke.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        uji, kal = isi[f], isi[(f + 1) % 5]
        latih = [i for h in range(5) if h not in (f, (f + 1) % 5) for i in isi[h]]
        assert not ({kelompok(nama[i]) for i in uji} & {kelompok(nama[i]) for i in latih + kal})
        assert not ({kelompok(nama[i]) for i in kal} & {kelompok(nama[i]) for i in latih})
        d = {"latih": [nama[i] for i in latih],
             "kalibrasi": [nama[i] for i in kal if not mustahil[i]],
             "uji": [nama[i] for i in uji if not mustahil[i]]}
        (ke / ("split-k%d.yaml" % f)).write_text(yaml.safe_dump(d, allow_unicode=True))
        print("lipatan", f, {k: len(v) for k, v in d.items()},
              "rerata sudut uji %.1f" % utama[uji].mean())


if __name__ == "__main__":
    main()
