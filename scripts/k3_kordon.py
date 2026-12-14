"""K3 -- acuan kedua dari anotasi ulang Kordon dkk. (data/zenodo-curated). Adendum K1u.

    K1_PUTARAN=k1u conda run -n skoliosis python scripts/k3_kordon.py
    K1_PUTARAN=k1u K1_UKUR=ukur-kordon.npz K1_AKHIRAN=-kordon conda run -n skoliosis python scripts/k1_analisis.py
Citra dan prediksi sama; hanya acuan yang diganti. Sudut utama acuan = maksimum 136 pasangan pada
landmark Kordon (definisi yang sama dengan label AASCE, yang cocok dengan geometri sampai 0,014 derajat).
Diganti untuk kalibrasi dan uji: ac, err, err_t. Citra dikeluarkan bila anotasi Kordon tidak lengkap
atau sudut utama Kordon > 90 derajat. Keluaran <cache>/ukur-kordon.npz (tidak dilacak) dan
results/<putaran>-kordon-kesepakatan.json (ringkasan, tanpa data per citra).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from scripts.k1_cache import KE, PUTARAN, RENCANA  # noqa: E402
from scripts.k1_ukur import sp  # noqa: E402
from scripts.x_bersama import vektor_kemiringan  # noqa: E402
from src.data import transforms as T  # noqa: E402
from src.data.annotations import AnotasiTakLengkap, muat_terkurasi  # noqa: E402
from src.data.dataset import DIR_XML  # noqa: E402

LG = ["dasar", "plafon", "p-resnet", "m-dropout", "m-ensemble"]


def main():
    U = dict(np.load(KE / "ukur.npz"))
    kor, gagal = {}, []
    for k in U:
        if k.endswith("|nama"):
            for n in (str(x) for x in U[k]):
                if n in kor or n in gagal:
                    continue
                try:
                    kor[n] = sp(vektor_kemiringan(muat_terkurasi(DIR_XML / (Path(n).stem + ".xml"))))
                except (AnotasiTakLengkap, FileNotFoundError):
                    gagal.append(n)
    keluar = set(gagal) | {n for n, a in kor.items() if a.max() > 90.0}
    V = {}
    for l in LG:
        for s in RENCANA[l]:
            for f in range(5):
                c = np.load(KE / ("%s-seed%d-k%d.npz" % (l, s, f)))
                for bag in ("kalibrasi", "uji"):
                    p = "%s|%d|%d|%s|" % (l, s, f, bag)
                    nm = [str(x) for x in U[p + "nama"]]
                    assert nm == [str(x) for x in c[bag + "_nama"]]
                    acK, eK, etK = np.zeros(len(nm)), np.zeros(len(nm)), np.zeros(len(nm))
                    for i, n in enumerate(nm):
                        if n in keluar:
                            continue
                        a0 = sp(vektor_kemiringan(T.terapkan_titik(c[bag + "_balik"][i], c[bag + "_mu"][i])))
                        j = int(a0.argmax()); aK = kor[n]
                        acK[i] = aK.max(); eK[i] = abs(U[p + "yh"][i] - acK[i]); etK[i] = abs(a0[j] - aK[j])
                    m = np.array([n not in keluar for n in nm])
                    for kk in [x for x in U if x.startswith(p)]:
                        V[kk] = U[kk][m]
                    V[p + "ac"], V[p + "err"], V[p + "err_t"] = acK[m], eK[m], etK[m]
    np.savez_compressed(KE / "ukur-kordon.npz", **V)
    # kesepakatan label pada citra uji (satu kali per citra)
    ac0, acK = [], []
    for f in range(5):
        p = "dasar|0|%d|uji|" % f
        ac0 += list(U[p + "ac"][[str(n) not in keluar for n in U[p + "nama"]]]); acK += list(V[p + "ac"])
    ac0, acK = np.array(ac0), np.array(acK); d = acK - ac0
    has = {"putaran": PUTARAN, "tak_lengkap": len(gagal), "kordon_gt90": len(keluar) - len(gagal), "n_uji": len(ac0),
           "selisih_utama": {"median_abs": round(float(np.median(np.abs(d))), 2), "rerata": round(float(d.mean()), 2),
                             "sd": round(float(d.std(ddof=1)), 2), "maks_abs": round(float(np.abs(d).max()), 2),
                             "gt5": int((np.abs(d) > 5).sum()), "gt10": int((np.abs(d) > 10).sum())},
           "spearman_ac_kordon": round(float(spearmanr(ac0, acK)[0]), 3)}
    (AKAR / "results" / ("%s-kordon-kesepakatan.json" % PUTARAN)).write_text(json.dumps(has, indent=1) + "\n")
    print(json.dumps(has, indent=1))


if __name__ == "__main__":
    main()
