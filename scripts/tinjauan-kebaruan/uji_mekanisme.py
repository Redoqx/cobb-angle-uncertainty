"""Dua pertanyaan terpisah.
1. Apakah arccos benar-benar ill-conditioned saat sudut kecil?
2. Apakah max-atas-pasangan sendiri cukup menghasilkan pembalikan?
"""
import numpy as np
rng = np.random.default_rng(0)

print("=== 1. sensitivitas sudut-antar-dua-garis terhadap derau arah ===")
print("theta  d(theta) rms untuk derau arah 0,01 rad   dcos/dtheta")
for th in [0.5, 2, 5, 10, 20, 40, 60, 80]:
    t = np.radians(th)
    u = np.array([1.0, 0.0])
    w = np.array([np.cos(t), np.sin(t)])
    d = []
    for _ in range(40000):
        # perturbasi arah kedua garis, 0,01 rad
        a = 0.01 * rng.standard_normal()
        b = 0.01 * rng.standard_normal()
        ua = np.array([np.cos(a), np.sin(a)])
        wb = np.array([np.cos(t + b), np.sin(t + b)])
        c = np.clip(abs(ua @ wb), 0, 1)
        d.append(np.degrees(np.arccos(c)) - th)
    d = np.array(d)
    print(f"{th:5.1f}  sd={d.std():7.4f} deg          {abs(np.sin(t)):.4f}")

print()
print("=== 2. max atas pasangan: 17 kemiringan, derau 1 derajat per vertebra ===")
print("kurva   kemiringan sebenarnya       max sebenarnya   max terukur (rerata)   sd")
skenario = {
    "lurus":  np.zeros(17),
    "ringan": np.linspace(-5, 5, 17),
    "sedang": np.linspace(-15, 15, 17),
    "berat":  np.linspace(-35, 35, 17),
}
for nama, alpha in skenario.items():
    benar = np.max(np.abs(alpha[:, None] - alpha[None, :]))
    got = []
    for _ in range(4000):
        a = alpha + 1.0 * rng.standard_normal(17)
        got.append(np.max(np.abs(a[:, None] - a[None, :])))
    got = np.array(got)
    print(f"{nama:7s} rentang {alpha.min():6.1f}..{alpha.max():5.1f}   "
          f"{benar:6.2f}          {got.mean():6.2f}            {got.std():5.3f}")
