# Does Propagated Landmark Uncertainty Rank Cobb Angle Error?

Code, fold lists, the protocol and result files for a patient-grouped reanalysis of
Cobb angle uncertainty on the public AASCE MICCAI 2019 collection. The analysis asks whether
uncertainty propagated from landmark variance through the official Cobb angle definition
ranks the error of the angle, beyond what calibrated coverage shows.

Most internal documents are written in Indonesian. File names and comments follow the same
convention.

## What this repository contains

| Path | Content |
|---|---|
| `src/` | Data loading, models, Cobb angle geometry, uncertainty propagation, evaluation |
| `scripts/` | Training, prediction, every analysis script, figure and table generation |
| `configs/split-k1/`, `configs/split-k1u/` | Folds as lists of file names (round 1 and the retrained round) |
| `docs/k1-protokol-konfirmatori.md` | Prespecified protocol, fixed before the first round was trained |
| `docs/k1u-amandemen-latih-ulang.md` | Amendment for retraining on audited components, fixed before retraining; later additions are in the log |
| `results/*.json`, `results/k1u/` | Every result file behind the tables, including estimates per fold and seed |
| `results/figur/` | Figures without radiograph pixels |
| `docs/reproduksi.md` | Step-by-step reproduction (Indonesian) |
| `docs/log-protokol.txt` | Dates of the protocol, amendment and result commits in the private development repository |

This repository is a snapshot of a private development repository and does not carry its commit
history. The development repository stays private because its history contains radiographs.
`docs/log-protokol.txt` lists the commits that fixed the protocol, the amendment and the
analysis code, with their dates. Those dates cannot be verified from this snapshot. Commit
hashes quoted in `docs/` refer to the development repository.

## What this repository does not contain

- **AASCE radiographs, landmarks and reference angles.** Obtain them from the source
  (`bash scripts/download_data.sh`). Folds refer to images by file name only.
- **Curated annotations of Kordon et al.** Download them from Zenodo,
  <https://doi.org/10.5281/zenodo.4413665>.
- **Spinal-AI2024 images, labels or per-image predictions.** The source repository carries
  no formal licence; only summary statistics are reported.
- **Trained weights.** The recipe and the folds are sufficient to train the networks again.
- **Manuscript sources.** The table generator `scripts/k1_naskah.py` writes into manuscript
  folders that are not part of this repository; every number it prints comes from the result
  files listed above.
- **Figures that show radiographs.** They are regenerated locally by
  `scripts/figures_contoh_radiograf.py` once the data are present. The example figure of the
  manuscript (`dx-k1-contoh`) shows network output only.

## Prediction cache

The cached predictions (predicted landmarks, predicted scale, predicted angles and file
names, without any reference quantity) are published as a separate archive with the
release of this repository. Unpack it at the root of the repository:

```bash
tar -xzf cache-prediksi-k1u.tar.gz      # -> results/e1-cache/k1u/
sha256sum -c --ignore-missing SHA256SUMS
```

## Reproducing the main analysis

Python 3.11; package versions are listed in `docs/manifest-pip-freeze.txt`. From the cache,
the main analysis runs on a CPU in about 15 minutes with 24 threads:

```bash
bash scripts/download_data.sh                 # AASCE, Kordon and Spinal-AI2024; no token needed
export K1_PUTARAN=k1u
python scripts/k1_ukur.py                     # per-image measurements from the cache
python scripts/k1_analisis.py                 # 25 primary tests -> results/k1u-utama.json
python scripts/k4_baca_ulang.py               # post hoc: errors found by re-reading -> results/k1u/k4-baca-ulang.json
```

Secondary analyses and retraining are described in `docs/reproduksi.md`. Retraining does not
reproduce the numbers exactly, even on the same machine, because GPU operations were not
deterministic.

## Licence

The code and the result files in this repository are released under the MIT licence
(`LICENSE`). The datasets remain under the terms of their providers and are not covered by
this licence.
