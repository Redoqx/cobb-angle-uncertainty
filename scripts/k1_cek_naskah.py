"""Cek naskah: rentang yang dikutip di teks = JSON; angka EN = ID; awal kalimat.

    python scripts/k1_cek_naskah.py [folder naskah]     # bawaan paper-diagnosis; versi DAJ: paper-daj

Setiap rentang "a to b" di teks EN dicari padanannya di antara rentang yang dihitung dari JSON.
Yang tidak berpadanan dicetak sebagai daftar periksa manual (bukan berarti salah).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
A = Path(__file__).resolve().parents[1]
J = lambda f: json.loads((A / "results" / f).read_text())  # noqa: E731
# analisis utama = K1u; putaran pertama (K1) hanya untuk pemeriksaan yang khusus putaran itu
K1 = J("k1u-utama.json"); K2 = J("k1u/k2b-lipatan.json"); SE = J("k1u/k1-sensitivitas.json"); KC = J("k1u/k2c-benih.json")
SL = J("k1u/k1-selisih.json"); K1A = J("k1-konfirmatori.json"); SEA = J("k1-sensitivitas.json"); KO = J("k1u-utama-kordon.json")
SP = J("k1u-spinal.json"); SEK = J("k1u/k1-sensitivitas-kordon.json")
L = K1["lengan"]; N = list(L)
U = lambda k, i=0: [L[l]["utama"][k][i] for l in N]
S = lambda k: [L[l]["sekunder"][k][0] for l in N]
D = lambda k, i=None: [L[l]["deskriptif"][k] if i is None else L[l]["deskriptif"][k][i] for l in N]
KF = lambda a, s, t, m: [L[l]["konformal"][a][s][t][m][0] for l in N]
DW = lambda a, s: [L[l]["konformal"][a][s]["selisih_lebar"]["T"] for l in N]
SK = ["konstan", "ternormalisasi", "pasangan_tetap", "deviasi", "keparahan"]
TS = ["ringan", "sedang", "berat"]; m = ("diag1", "diag04", "korelasi", "t3", "donor")
p = lambda v: [100 * x for x in v]
R = {"rho_off -.05..+.04": U("rho_sd_err"), "bench .16...29": U("benchmark"), "fix .07...20": U("rho_tetap_err_t"), "bench fix .20...23": U("benchmark_tetap"),
     "gabung -.01..+.01": [L[l]["utama"]["rho_gabungan"] for l in N], "seed ref -.06..+.03": L["dasar"]["utama"]["per_seed"], "yhat .06...13": U("rho_yhat_err"), "err~sev .24...34": S("err~keparahan"),
     "MAE 7.0..7.8": D("MAE_utama"), "cov90 88.5..93.9": p(sum([KF("0.1", s, "semua", "cakupan") for s in SK], [])), "cov95 93.9..96.2": p(sum([KF("0.05", s, "semua", "cakupan") for s in SK], [])),
     "H4 90 .4..5.8": DW("0.1", "ternormalisasi"), "95 2.4..39.6": DW("0.05", "ternormalisasi"), "tetap -1.2..1.8": DW("0.1", "pasangan_tetap"), "dev 3.4..8.2": DW("0.1", "deviasi"),
     "sev 3.9..6.4": DW("0.1", "keparahan"), "sev95 13.4..18.7": DW("0.05", "keparahan"),
     "konst ringan 97.5..100": p(KF("0.1", "konstan", "ringan", "cakupan")), "konst berat 79.2..83.4": p(KF("0.1", "konstan", "berat", "cakupan")), "rambat berat 79.2..86.8": p(KF("0.1", "ternormalisasi", "berat", "cakupan")),
     "sev ringan 90.6..96.2": p(KF("0.1", "keparahan", "ringan", "cakupan")), "sev sedang 87.9..91.8": p(KF("0.1", "keparahan", "sedang", "cakupan")), "sev berat 88.7..91.2": p(KF("0.1", "keparahan", "berat", "cakupan")),
     "lebar ringan 25..29": KF("0.1", "keparahan", "ringan", "lebar"), "lebar berat 53..61": KF("0.1", "keparahan", "berat", "lebar"),
     "diketahui .14...47": [K2[l][h]["sd~maks"][0] for l in N for h in m], "donor skor .03...09": S("K3z_sd~err"), "donor mentah -.10..-.03": S("K3r_sd~err"),
     "oracle tetap .02...11": S("oracle_tetap~err_t"), "oracle resmi -.10...04": S("oracle~err"), "donor tetap .13...18": S("K3z_tetap~err_t"),
     "infl ringan 9..31": D("inflasi_tertil", 0), "infl berat 5..15": D("inflasi_tertil", 2), "bias berat -9.2..-5.8": D("galat_bertanda_tertil", 2), "bias ringan -1.4...9": D("galat_bertanda_tertil", 0),
     "beda 82..86": p(D("beda_PR")), "pil -6.6..-5.4": D("pil_rerata"), "var pil 48..55": D("var_pil"), "var kem 83..104": D("var_kem"), "kov -32..-22": D("kov_kem_pil"),
     "untung donor .04...11": [SL["donor_terskala-bebas"][l]["T"] for l in N], "sd-konst -.43..-.30": [SL["keparahan: sd-konstan"][l]["T"] for l in N]}
V = SEA["varian"]; VU = SE["varian"]; BR = ("bersih_radiograf", "bersih_pasien20", "bersih_pasien12"); Q = lambda n, k: [V[n]["rincian"][l][k] for l in N]
LT = lambda a, k, m: [SE["lantai"]["asli"][a][l][k][m] for l in N]; KS = ("konstan|tanpa", "ternormalisasi|tanpa", "ternormalisasi|2.5", "ternormalisasi|p10", "deviasi|tanpa", "deviasi|2.5", "deviasi|p10", "keparahan|tanpa")
sama = lambda n: sum((V[n]["uji"][h][l]["p_holm25"] <= .05) == (K1A["primer"][h][l]["p_holm25"] <= .05) for h in ("H1", "H2", "H3", "H4", "H5") for l in N)
QU = lambda n, k: [VU[n]["rincian"][l][k] for l in N]
R.update({"batas atas asli": [x[1] for x in QU("asli", "rho_off_simultan95")], "batas atas bersih maks <.2": sum([[x[1] for x in Q(n, "rho_off_simultan95")] for n in BR], []),
          "keputusan sama 23..25": [sama(n) for n in BR], "H1 ens p12 .098": [V["bersih_pasien12"]["uji"]["H1"]["m-ensemble"]["p_holm25"]],
          "MAE naik .1...3": sum([[a - b for a, b in zip(Q(n, "MAE"), Q("asli", "MAE"))] for n in BR], []), "bias berat bersih -10.6..-6.9": [V["bersih_pasien20"]["sekunder"][l]["bias_berat"] for l in N],
          "untung donor bersih .04...12": [V["bersih_pasien20"]["sekunder"][l]["donor-bebas"][0] for l in N], "bench R500 beda": [abs(VU["asli"]["uji"]["H1"][l]["T"] - K1["primer"]["H1"][l]["T"]) for l in N],
          "galat MC": QU("asli", "galat_mc"), "klip atas 90 <=47.8": sum([[x[1][1] for x in LT("0.1", k, "lebar_klip")] for k in KS], []), "klip atas 95 <=60.8": sum([[x[1][1] for x in LT("0.05", k, "lebar_klip")] for k in KS], []),
          "cov lantai 90 88.5..93.5": p(sum([[x[0] for x in LT("0.1", k, "cakupan")] for k in KS], [])), "cov lantai 95 93.9..96.2": p(sum([[x[0] for x in LT("0.05", k, "cakupan")] for k in KS], [])),
          "atas dev tanpa/2.5/p10 90: 7396.9 80.4 4650.8": [LT("0.1", "deviasi|" + z, "lebar")[1][1][1] for z in ("tanpa", "2.5", "p10")], "rambat klip .1..4.4": [x[0] for x in LT("0.1", "ternormalisasi|tanpa", "klip-konstan")],
          "sev klip 3.6..6.1": [x[0] for x in LT("0.1", "keparahan|tanpa", "klip-konstan")], "K2c donor .10...22": [KC[l]["donor"]["rho"][0] for l in N], "K2c cocok .10...48": [KC[l][h]["rho"][0] for l in N for h in m], "cov90 bersih 88.0..93.7": p([x for l in N for x in V["bersih_pasien20"]["rincian"][l]["cakupan90"].values()]),
          **{"bersih berat " + k: p([V["bersih_pasien20"]["sekunder"][l]["cakupan90_berat"][k] for l in N]) for k in ("konstan", "ternormalisasi", "keparahan")},
          "untung donor tanpa taut": [V["bersih_pasien20"]["donor_tanpa_taut_kalibrasi"][l] for l in N], "K2c beda <=.014": [KC["beda_maks_tanpa_donor"]],
          "ci90 sev terkecil >0": [SE["ekuivalensi"][a][l]["ci90"][0] for a in ("0.1", "0.05") for l in N] + [LT(a, "keparahan|tanpa", "klip-konstan_ci90")[i][0] for a in ("0.1", "0.05") for i in range(5)]})
KD = J("k1u/k2d-skor-interval.json"); KE = J("k1u/k2e-bias-dependensi.json")
ID = lambda v, a, s, k, j="T": [KD[v][a][l][s][k][j] for l in N]
R.update({"IS rambat-konst -1.8..+2.1": ID("asli", "0.1", "ternormalisasi", "skor_interval-konstan"),
          "IS rambat ci90 bawah <0": [x[0] for x in ID("asli", "0.1", "ternormalisasi", "skor_interval-konstan", "ci90")],
          "IS rambat ci90 atas >0": [x[1] for x in ID("asli", "0.1", "ternormalisasi", "skor_interval-konstan", "ci90")],
          "sama rambat -0.3..+2.3": ID("asli", "0.1", "ternormalisasi", "lebar_cakupan_sama-konstan"),
          "IS tetap resnet -3.5": [KD["asli"]["0.1"]["p-resnet"]["pasangan_tetap"]["skor_interval-konstan"]["T"]],
          "IS sev +4.2..+7.6": ID("asli", "0.1", "keparahan", "skor_interval-konstan"),
          "efek bias |.|<=.01": [abs(KE["asli"][l]["efek_bias"][0]) for l in N],
          "efek dependensi .08...19": [KE["asli"][l]["efek_dependensi"][0] for l in N],
          "acak < bebas (selisih <0)": [KE["asli"][l]["acak"]["rho"][0] - KE["asli"][l]["bebas"] for l in N],
          "dep ci bawah asli (ens >0)": [KE["asli"][l]["efek_dependensi"][1][0] for l in N],
          "dep ci atas": [KE["asli"][l]["efek_dependensi"][1][1] for l in N]})
# putaran pertama, Kordon, Spinal
lol = lambda P, k="p_holm25": {h: sum(P[h][l][k] <= .05 for l in N) for h in P}  # noqa: E731
print("lolos K1u", lol(K1["primer"]), "| K1", lol(K1A["primer"]), "| Kordon", lol(KO["primer"]), "| Spinal", lol(SP["uji"], "p_holm20"))
gagal = lambda P, k="p_holm25": {h: [l for l in N if P[h][l][k] > .05] for h in P}  # noqa: E731
print("gagal K1u", gagal(K1["primer"])); print("gagal Kordon", gagal(KO["primer"])); print("gagal Spinal", gagal(SP["uji"], "p_holm20"))
R.update({"K1 rho_off": [K1A["lengan"][l]["utama"]["rho_sd_err"][0] for l in N],
          "Kordon rho_off": [KO["lengan"][l]["utama"]["rho_sd_err"][0] for l in N],
          **{"Kordon %s T" % h: [KO["primer"][h][l]["T"] for l in N] for h in KO["primer"]},
          **{"K1u %s T" % h: [K1["primer"][h][l]["T"] for l in N] for h in K1["primer"]},
          "Spinal MAE": [SP["lengan"][l]["MAE"] for l in N], "Spinal rho_off": [SP["lengan"][l]["sd~err"][0] for l in N],
          "Spinal bench": [SP["lengan"][l]["bench"][0] for l in N], **{"Spinal %s T" % h: [SP["uji"][h][l]["T"] for l in N] for h in SP["uji"]},
          "Spinal cov90 konst": p([SP["lengan"][l]["konformal"]["0.1"]["konstan"]["cakupan"][0] for l in N]),
          "Spinal cov90 tern": p([SP["lengan"][l]["konformal"]["0.1"]["ternormalisasi"]["cakupan"][0] for l in N]),
          "Spinal cov95 konst": p([SP["lengan"][l]["konformal"]["0.05"]["konstan"]["cakupan"][0] for l in N]),
          "Spinal IS konst": [SP["lengan"][l]["konformal"]["0.1"]["konstan"]["skor_interval"][0] for l in N],
          "Spinal IS tern": [SP["lengan"][l]["konformal"]["0.1"]["ternormalisasi"]["skor_interval"][0] for l in N],
          "rho_off simultan atas K1u": [x[1] for x in QU("asli", "rho_off_simultan95")], "rho_off ci95 atas K1u": [x[1] for x in QU("asli", "rho_off_ci95")]})
K4 = J("k1u/k4-baca-ulang.json")["lengan"]
for b in ("0.1", "0.2", "0.3"):
    for s in ("sd", "yh", "err", "yh-sd"):
        for q, f in (("tangkap10", 100), ("tangkap5", 100), ("selisih_MAE", 1)):
            R["K4 %s %s %s" % (b, s, q)] = [f * K4[l][b][s][q][0] for l in N]
R["K4 m-dropout yh-sd ci"] = [100 * x for x in K4["m-dropout"]["0.2"]["yh-sd"]["tangkap10"][1]]
R["Spinal cov95 tern"] = p([SP["lengan"][l]["konformal"]["0.05"]["ternormalisasi"]["cakupan"][0] for l in N])
for s in SK:
    for a in ("0.1", "0.05"):
        R["IS %s %s" % (s, a)] = [KD["asli"][a][l][s]["skor_interval-konstan"]["T"] for l in N] if s != "konstan" else [0]
        R["sama %s %s" % (s, a)] = [KD["asli"][a][l][s]["lebar_cakupan_sama-konstan"]["T"] for l in N] if s != "konstan" else [0]
for k, v in R.items():
    print("%-28s %8.3f %8.3f" % (k, min(v), max(v)))
print("IS ci90 di atas nol, sev:", [x[0] > 0 for x in ID("asli", "0.1", "keparahan", "skor_interval-konstan", "ci90")],
      "tetap:", [x[1] < 0 for x in ID("asli", "0.1", "pasangan_tetap", "skor_interval-konstan", "ci90")])
print("IS terendah:", [min(SK, key=lambda s: KD["asli"]["0.1"][l][s]["skor_interval"][0]) for l in N])
print("KI persentil 90% tertutup ekuivalensi:", [L[l]["ekuivalensi_5deg"] for l in N], "H4 persentil >0:", [L[l]["konformal"]["0.1"]["ternormalisasi"]["selisih_lebar"]["ci95"][0] > 0 for l in N])
PS = [("01-introduction", "01-pendahuluan"), ("02-background", "02-latar"), ("03-analysis", "03-analisis"), ("04-protocol", "04-protokol"), ("05-results", "05-hasil"), ("06-discussion", "06-diskusi"), ("07-conclusion", "07-kesimpulan")]
P = A / (sys.argv[1] if len(sys.argv) > 1 else "paper-diagnosis")


def bersih(t):
    t = re.sub(r"(?<!\\)%.*", "", t); t = re.sub(r"\\(label|ref|cite|eqref|input|includegraphics)(\[[^]]*\])?\{[^}]*\}", "", t)
    return re.sub(r"\\begin\{tabular\}\{.*\}", "", t)


def angka(t):
    t = bersih(t).replace("{,}", ".")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    return Counter(re.findall(r"\d+(?:\.\d+)?", t))


def abst(f):
    t = (P / f).read_text(); return t[t.index("\\begin{abstract}"):t.index("\\end{abstract}")]


for e, i in PS + [(None, None)]:
    a, b = (abst("main.tex"), abst("main-id.tex")) if e is None else ((P / "sections" / (e + ".tex")).read_text(), (P / "sections-id" / (i + ".tex")).read_text())
    x, y = angka(a), angka(b)
    print(e or "abstrak", "hanya EN:", dict(x - y), "| hanya ID:", dict(y - x))
    la = set(re.findall(r"\\(?:label|ref|cite|eqref)\{[^}]*\}", a)); lb = set(re.findall(r"\\(?:label|ref|cite|eqref)\{[^}]*\}", b))
    if la ^ lb: print("   beda label/sitasi:", la ^ lb)
for f in list((P / "sections").glob("0*.tex")) + list((P / "sections-id").glob("0*.tex")) + [P / "main.tex", P / "main-id.tex"]:
    t = bersih(f.read_text())
    for mm in re.finditer(r"(?:[.:?]\s+|\n\n)((?:And|But|So|Or|Which|Because|Dan|Tetapi|Sedangkan|Sehingga|Karena|Yang|Atau|Namun)\b[^.]{0,50}|[\d$][^.]{0,40})", t):
        print(f.name, "->", mm[1].replace("\n", " "))


# rentang di prosa EN vs rentang JSON, dibulatkan pada banyaknya desimal yang dikutip
TOL = [(min(v), max(v)) for v in R.values()]
TOL += [(min(v[0], v[1]), max(v[0], v[1])) for v in ([-b, -a] for a, b in TOL)]
lolos, sisa = 0, []
for f in [P / "main.tex"] + sorted((P / "sections").glob("0*.tex")):
    t = bersih(f.read_text())
    for mm in re.finditer(r"([+-]?\d+(?:\.\d+)?)\\?%?\$?(?:\\dg\$?)?\s+to\s+\$?([+-]?\d+(?:\.\d+)?)", t):
        d = max(len(x.partition(".")[2]) for x in mm.groups()); a, b = map(float, mm.groups())
        cocok = any(abs(a - x) <= .5 * 10 ** -d + 1e-9 and abs(b - y) <= .5 * 10 ** -d + 1e-9 for x, y in TOL)
        lolos += cocok
        if not cocok: sisa.append("%s: %s | %s" % (f.name, mm[0].replace("\n", " "), " ".join(t[max(0, mm.start() - 70):mm.start()].split())))
print("\nrentang cocok dengan JSON: %d | periksa manual: %d" % (lolos, len(sisa)))
print("\n".join(sisa))
