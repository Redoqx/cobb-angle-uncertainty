"""Tabel (EN + ID) dan figur naskah diagnosis dari JSON K1/K2b/K1c. Tidak ada angka baru.

    conda run -n skoliosis python scripts/k1_naskah.py
Keluaran: paper-diagnosis/sections{,-id}/tab-*.tex (IEEE, caption judul saja),
          paper-daj/sections{,-id}/tab-*.tex (DAJ, judul + deskripsi); results/figur/dx-k1-*.{pdf,png}
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scripts.figures_diagnosis import GRID, LENGAN, NAMA, PENANDA, TINTA2, WARNA, simpan  # noqa: E402

R = AKAR / "results"
RU = R / "k1u"                       # analisis utama naskah revisi: K1u (docs/k1u-amandemen-latih-ulang.md)
J = lambda p: json.loads(p.read_text())  # noqa: E731
K1 = J(R / "k1u-utama.json")
K1A = J(R / "k1-konfirmatori.json")           # putaran pertama (lipatan K1)
KO = J(R / "k1u-utama-kordon.json")           # K1u dengan acuan Kordon
SP = J(R / "k1u-spinal.json")                 # Spinal-AI2024 subset 5 (sintetis, eksternal)
K2 = J(RU / "k2b-lipatan.json")
DO = J(RU / "k1c-dosis.json")
SE = J(RU / "k1-sensitivitas.json")
SEA = J(R / "k1-sensitivitas.json")           # sensitivitas putaran pertama
SEK = J(RU / "k1-sensitivitas-kordon.json")
K2C = J(RU / "k2c-benih.json")
K2D = J(RU / "k2d-skor-interval.json")
K2E = J(RU / "k2e-bias-dependensi.json")
K4 = J(RU / "k4-baca-ulang.json")             # hasil baca ulang (pasca-hoc), hanya versi DAJ
LB = {"en": dict(zip(LENGAN, ("Reference", "Capped", "ResNet-50", "MC dropout", "Deep ensemble"))),
      "id": dict(zip(LENGAN, ("Acuan", "Plafon", "ResNet-50", "MC \\emph{dropout}", "\\emph{Deep ensemble}")))}


def s(x, d=2, plus=True):
    t = ("%+.*f" if plus else "%.*f") % (d, x)
    t = re.sub(r"^([+-])(0\.0*)$", r"\2", t)
    return "$%s$" % t


def rr(v, d=2):
    return "\\begin{tabular}[c]{@{}c@{}}%s\\\\{}[%s, %s]\\end{tabular}" % (s(v[0], d), s(v[1][0], d), s(v[1][1], d))


def r(v, d=2, plus=True):
    return "%s [%s, %s]" % (s(v[0], d, plus), s(v[1][0], d, plus), s(v[1][1], d, plus))


def u(x, d=1):
    return "%.*f" % (d, x)


def ru(v, d=1, pct=False):
    f = 100 if pct else 1
    return "%s [%s, %s]" % tuple(u(f * x, d) for x in (v[0], v[1][0], v[1][1]))


# Deskripsi singkat caption untuk versi Decision Analytics Journal (paper-daj/): Elsevier meminta
# caption berupa judul singkat lalu deskripsi. Versi IEEE Access (paper-diagnosis/) tetap hanya judul.
DESK = {
    "adaptive": (
        "Retrained analysis on 478 images. MAE, mean absolute error of the main angle; $\\rho$, Spearman "
        "correlation with the absolute error; benchmark, the value expected if the model's noise law were true. "
        "Brackets give 95\\% cluster-bootstrap intervals",
        "Analisis latih ulang pada 478 citra. MAE, galat absolut rerata sudut utama; $\\rho$, korelasi Spearman "
        "dengan galat absolut; tolok ukur, nilai yang diharapkan bila hukum derau model benar. Kurung siku memuat "
        "interval \\emph{bootstrap} berklaster 95\\%"),
    "primary": (
        "Retrained analysis. Each cell gives the effect, its simultaneous 95\\% interval, and the $P$ value adjusted "
        "by Holm over 25 tests, with the raw value in parentheses. Symbols: $\\rho_{\\mathrm{off}}$ and $\\rho_{\\mathrm{fix}}$, "
        "rank correlation of spread with the error of the official angle and of a fixed vertebra pair; "
        "$\\hat{\\varphi}_1$, predicted main angle",
        "Analisis latih ulang. Setiap sel memuat efek, interval simultan 95\\%, dan nilai $P$ terkoreksi Holm atas "
        "25 uji, dengan nilai mentah dalam kurung. Simbol: $\\rho_{\\mathrm{off}}$ dan $\\rho_{\\mathrm{fix}}$, korelasi "
        "peringkat sebaran dengan galat sudut resmi dan galat pasangan vertebra tetap; $\\hat{\\varphi}_1$, sudut "
        "utama prediksi"),
    "round1": (
        "Networks trained on folds grouped by file number, before the audit of linked images. Cells and symbols "
        "as in Table~\\ref{tab:primary}",
        "Jaringan yang dilatih pada lipatan berkelompok nomor berkas, sebelum audit citra bertaut. Isi sel dan "
        "simbol seperti pada Tabel~\\ref{tab:primary}"),
    "conformal": (
        "Split conformal intervals on the test images of the retrained folds. Width $-$ constant is the difference "
        "from the constant width with its 95\\% interval. Fixed-pair, spread of a fixed vertebra pair; expected "
        "deviation, mean absolute difference between sampled and predicted angle; severity-scaled, "
        "$\\hat{\\varphi}_1 + 10^\\circ$",
        "Interval \\emph{split conformal} pada citra uji lipatan latih ulang. Lebar $-$ konstan adalah selisih "
        "terhadap lebar konstan dengan interval 95\\%. Pasangan tetap, sebaran pasangan vertebra tetap; deviasi "
        "harapan, selisih absolut rerata antara sudut sampel dan sudut prediksi; sebanding keparahan, "
        "$\\hat{\\varphi}_1 + 10^\\circ$"),
    "tertile": (
        "Tertiles of the reference angle, with limits at $28.6$ and $43.3^\\circ$. Scores as in "
        "Table~\\ref{tab:conformal}",
        "Tertil sudut acuan, dengan batas $28.6$ dan $43.3^\\circ$. Skor seperti pada Tabel~\\ref{tab:conformal}"),
    "tertile95": (
        "Tertiles and scores as in Table~\\ref{tab:tertile}",
        "Tertil dan skor seperti pada Tabel~\\ref{tab:tertile}"),
    "known": (
        "Spread of the sampled official angle. Simulated rows give the mean over draws with the 2.5th to 97.5th "
        "percentile range; real-error rows give 95\\% cluster-bootstrap intervals",
        "Sebaran sudut resmi hasil sampel. Baris simulasi memuat rerata atas tarikan dengan rentang persentil ke-2.5 "
        "sampai ke-97.5; baris galat nyata memuat interval \\emph{bootstrap} berklaster 95\\%"),
    "separate": (
        "As Table~\\ref{tab:known}, with separate random generators for the truth and the score and with donors "
        "drawn from two disjoint halves of the calibration groups. Brackets give the 2.5th to 97.5th percentile "
        "range over draws",
        "Seperti Tabel~\\ref{tab:known}, dengan pembangkit acak terpisah untuk kebenaran dan skor serta donor dari "
        "dua paruh kelompok kalibrasi yang saling lepas. Kurung siku memuat rentang persentil ke-2.5 sampai ke-97.5 "
        "atas tarikan"),
    "factorial": (
        "Rank correlation of the official-angle spread with the real error when the noise in the score is donor "
        "residuals with or without their shared mean (bias) and their dependence between coordinates. The last two "
        "rows are paired differences. Brackets give 95\\% cluster-bootstrap intervals",
        "Korelasi peringkat sebaran sudut resmi dengan galat nyata bila derau pada skor berupa residual donor dengan "
        "atau tanpa rerata bersamanya (bias) dan dependensi antarkoordinatnya. Dua baris terakhir adalah selisih "
        "berpasangan. Kurung siku memuat interval \\emph{bootstrap} berklaster 95\\%"),
    "sensitivity": (
        "Columns H1--H5 give the number of the five configurations in which the hypothesis is supported after Holm "
        "correction. Columns $\\rho_{\\mathrm{off}}$ and MAE give ranges over configurations; upper limit, the simultaneous "
        "95\\% upper limit of $\\rho_{\\mathrm{off}}$",
        "Kolom H1--H5 memuat jumlah dari lima konfigurasi yang mendukung hipotesis sesudah koreksi Holm. "
        "Kolom $\\rho_{\\mathrm{off}}$ dan MAE memuat rentang atas konfigurasi; batas atas, batas atas simultan 95\\% "
        "dari $\\rho_{\\mathrm{off}}$"),
    "floor": (
        "Floors are $2.5^\\circ$ or the 10th percentile of the calibration scores; bounded intervals are cut to "
        "$[0, 90^\\circ]$. Cov., coverage (\\%); bounded $-$ const., difference from the bounded constant width "
        "with its 90\\% interval",
        "Lantai berupa $2.5^\\circ$ atau persentil ke-10 skor kalibrasi; interval berbatas dipotong ke "
        "$[0, 90^\\circ]$. Cak., cakupan (\\%); berbatas $-$ konst., selisih terhadap lebar konstan berbatas "
        "dengan interval 90\\%"),
    "equivalence": (
        "Differences in mean width with 90\\% intervals; bounded intervals are cut to $[0, 90^\\circ]$. "
        "Equivalence within a margin holds when the whole interval lies inside it. A margin of $\\pm 10^\\circ$ still "
        "allows each limit to move by $5^\\circ$",
        "Selisih lebar rerata dengan interval 90\\%; interval berbatas dipotong ke $[0, 90^\\circ]$. Ekuivalensi "
        "dalam suatu margin berlaku bila seluruh interval berada di dalamnya. Margin $\\pm 10^\\circ$ masih "
        "membolehkan setiap batas bergeser $5^\\circ$"),
    "review": (
        "Share (\\%) of main-angle errors above $10^\\circ$ found when the given share of each test fold is re-read, "
        "highest score first; post hoc. Random choice finds a share equal to the budget. Perfect, ranking by the error itself. "
        "Brackets give 95\\% cluster-bootstrap intervals",
        "Bagian (\\%) galat sudut utama di atas $10^\\circ$ yang ditemukan bila bagian tertentu dari setiap lipatan uji "
        "dibaca ulang, mulai dari skor tertinggi; pasca-hoc. Pemilihan acak menemukan bagian sebesar anggarannya. Sempurna, "
        "pengurutan menurut galat itu sendiri. Kurung siku memuat interval \\emph{bootstrap} berklaster 95\\%"),
    "score": (
        "Interval score (IS) of the bounded intervals, where lower is better, and the width each score needs to "
        "reach the same coverage on the test images (matched), an oracle diagnostic. Differences from the constant "
        "width carry 90\\% intervals",
        "Skor interval (IS) dari interval berbatas, makin rendah makin baik, dan lebar yang dibutuhkan tiap skor "
        "untuk mencapai cakupan yang sama pada citra uji (disamakan), sebuah diagnostik oracle. Selisih terhadap "
        "lebar konstan disertai interval 90\\%"),
    "spinal": (
        "Synthetic images ($n = 1000$); intervals calibrated on AASCE. Effects as in Table~\\ref{tab:primary}; "
        "$^{\\ast}$ marks a Holm-adjusted $P < 0.05$ over 20 tests. Const., constant width; norm., normalised width",
        "Citra sintetis ($n = 1000$); interval dikalibrasi pada AASCE. Efek seperti pada Tabel~\\ref{tab:primary}; "
        "$^{\\ast}$ menandai $P$ terkoreksi Holm $< 0.05$ atas 20 uji. Konst., lebar konstan; tern., lebar ternormalisasi"),
}


# kelompok pasien hanya diduga, jadi judul versi DAJ tidak menyebutnya sebagai fakta
JUDUL_DAJ = (("on Patient-Grouped Folds", "on the Retrained Folds"), ("Lipatan per Pasien", "Lipatan Latih Ulang"))


def tulis(nama, en, id_, hanya_daj=False):
    for bhs, isi0 in (("", en), ("-id", id_)):
        for naskah, desk in (("paper-diagnosis", None), ("paper-daj", DESK[nama][bhs == "-id"]))[hanya_daj:]:
            isi = isi0
            if desk:
                assert isi.count("}\n\\label{tab:") == 1, nama
                isi = isi.replace("}\n\\label{tab:", ". %s.}\n\\label{tab:" % desk, 1)
                for a, b in JUDUL_DAJ: isi = isi.replace(a, b)
            if bhs:
                isi = re.sub(r"(?<=\d)\.(?=\d)", "@@", isi)
                # di dalam $...$ koma perlu {,}; di luar cukup koma
                isi = re.sub(r"\$[^$]*\$", lambda m: m[0].replace("@@", "{,}"), isi).replace("@@", ",")
                isi = re.sub(r"(?<=[\d$]), (?=[\d$+-])", "; ", isi)   # selang pada versi ID: [a; b]
            (AKAR / ("%s/sections%s" % (naskah, bhs)) / ("tab-%s.tex" % nama)).write_text(
                "%% dibangkitkan scripts/k1_naskah.py; jangan disunting tangan\n" + isi)


def tabel(env, cap, lab, kol, kepala, baris, kecil="\\footnotesize", tcol="4pt"):
    return ("\\begin{%s}[!t]\n\\caption{%s}\n\\label{tab:%s}\n\\centering\n%s\n\\setlength{\\tabcolsep}{%s}\n"
            "\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{%s}\n"
            % (env, cap, lab, kecil, tcol, kol, kepala, "\n".join(baris), env))


def tab_adaptif():
    def isi(b):
        out = []
        for l in LENGAN:
            v = K1["lengan"][l]; x, de = v["utama"], v["deskriptif"]
            out.append("%s & %s & %s & %s & %s & %s & %s & %s \\\\\\addlinespace" % (
                LB[b][l], u(de["MAE_utama"]), rr(x["rho_sd_err"]), rr(x["benchmark"]), rr(x["rho_tetap_err_t"]),
                rr(x["benchmark_tetap"]), rr(x["rho_sd_keparahan"]), rr(x["rho_yhat_err"])))
        return out
    en = tabel("table*", "Adaptivity of the Main Angle on Patient-Grouped Folds", "adaptive", "lccccccc",
               " & MAE & \\multicolumn{2}{c}{Official angle, $|$error$|$} & \\multicolumn{2}{c}{Fixed pair, its $|$error$|$} & Spread vs. & Predicted angle \\\\\n"
               "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nConfiguration & ($^\\circ$) & $\\rho$ [95\\% CI] & benchmark & $\\rho$ [95\\% CI] & benchmark & severity & vs.\\ $|$error$|$ \\\\",
               isi("en"), "\\footnotesize", "5pt")
    id_ = tabel("table*", "Keadaptifan Sudut Utama pada Lipatan per Pasien", "adaptive", "lccccccc",
                " & MAE & \\multicolumn{2}{c}{Sudut resmi, $|$galat$|$} & \\multicolumn{2}{c}{Pasangan tetap, $|$galat$|$-nya} & Sebaran lawan & Sudut prediksi \\\\\n"
                "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\nKonfigurasi & ($^\\circ$) & $\\rho$ [CI 95\\%] & tolok ukur & $\\rho$ [CI 95\\%] & tolok ukur & keparahan & lawan $|$galat$|$ \\\\",
                isi("id"), "\\footnotesize", "5pt")
    tulis("adaptive", en, id_)


def tab_primer(sumber=None, lab="primary", kap=None):
    P = sumber or K1["primer"]
    H = {"H1": ("benchmark $-\\ \\rho_{\\mathrm{off}}$", "tolok ukur $-\\ \\rho_{\\mathrm{off}}$"),
         "H2": ("$\\rho_{\\mathrm{fix}} - \\rho_{\\mathrm{off}}$",) * 2,
         "H3": ("$-\\rho$(spread, severity)", "$-\\rho$(sebaran, keparahan)"),
         "H4": ("width, normalised $-$ constant ($^\\circ$)", "lebar, ternormalisasi $-$ konstan ($^\\circ$)"),
         "H5": ("$\\rho(\\hat{\\varphi}_1, |\\mathrm{error}|)$", "$\\rho(\\hat{\\varphi}_1, |\\mathrm{galat}|)$")}

    def isi(b):
        out = []
        for h in H:
            d = 1 if h == "H4" else 2
            sel = []
            for l in LENGAN:
                v = P[h][l]
                sel.append("\\begin{tabular}[c]{@{}c@{}}%s\\\\{}[%s, %s]\\\\$%.3f$ ($%.4f$)\\end{tabular}" % (
                    s(v["T"], d), s(v["simultan95"][0], d), s(v["simultan95"][1], d), v["p_holm25"], v["p"]))
            out.append("%s & %s & %s \\\\\\addlinespace" % (h, H[h][b == "id"], " & ".join(sel)))
        return out
    for_ = lambda b, cap, k1, k2: tabel("table*", cap, lab, "llccccc", "%s & %s & %s \\\\" % (  # noqa: E731
        k1, k2, " & ".join(LB[b][l] for l in LENGAN)), isi(b))
    tulis(lab, for_("en", kap[0] if kap else "Primary Hypotheses: Effects, Simultaneous 95\\% Intervals, and Holm-Adjusted (Raw) \\textit{P} Values", "", "Effect"),
          for_("id", kap[1] if kap else "Hipotesis Primer: Efek, Interval Simultan 95\\%, dan Nilai \\textit{P} Terkoreksi Holm (Mentah)", "", "Efek"))


SK = {"konstan": ("constant", "konstan"), "ternormalisasi": ("propagated spread", "sebaran rambat"),
      "pasangan_tetap": ("fixed-pair spread", "sebaran pasangan tetap"), "deviasi": ("expected deviation", "deviasi harapan"),
      "keparahan": ("severity-scaled", "sebanding keparahan")}


def tab_konformal():
    def isi(b):
        out = []
        for l in LENGAN:
            for j, (k, nm) in enumerate(SK.items()):
                v = K1["lengan"][l]["konformal"]; sel = []
                for a in ("0.1", "0.05"):
                    x = v[a][k]["semua"]; sel += [ru(x["cakupan"], 1, True), ru(x["lebar"])]
                    if k == "konstan":
                        sel.append("--")
                    else:
                        z = v[a][k]["selisih_lebar"]; sel.append(r([z["T"], z["ci95"]], 1))
                out.append("%s & %s & %s \\\\" % (LB[b][l] if j == 0 else "", nm[b == "id"], " & ".join(sel)))
            if l != LENGAN[-1]:
                out.append("\\midrule")
        return out
    kep = ("Configuration & Score & \\multicolumn{3}{c}{90\\% level} & \\multicolumn{3}{c}{95\\% level} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
           " & & coverage (\\%) & width ($^\\circ$) & width $-$ constant & coverage (\\%) & width ($^\\circ$) & width $-$ constant \\\\")
    kid = ("Konfigurasi & Skor & \\multicolumn{3}{c}{Tingkat 90\\%} & \\multicolumn{3}{c}{Tingkat 95\\%} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
           " & & cakupan (\\%) & lebar ($^\\circ$) & lebar $-$ konstan & cakupan (\\%) & lebar ($^\\circ$) & lebar $-$ konstan \\\\")
    tulis("conformal", tabel("table*", "Coverage and Mean Width of Every Score", "conformal", "llcccccc", kep, isi("en"), "\\scriptsize", "3pt"),
          tabel("table*", "Cakupan dan Lebar Rerata Setiap Skor", "conformal", "llcccccc", kid, isi("id"), "\\scriptsize", "3pt"))


def tab_tertil():
    T = ("ringan", "sedang", "berat")

    def isi(b, a):
        out = []
        for l in LENGAN:
            for j, (k, nm) in enumerate(SK.items()):
                x = K1["lengan"][l]["konformal"][a][k]
                sel = [ru(x[t]["cakupan"], 1, True) for t in T] + [ru(x[t]["lebar"]) for t in T]
                out.append("%s & %s & %s \\\\" % (LB[b][l] if j == 0 else "", nm[b == "id"], " & ".join(sel)))
            if l != LENGAN[-1]:
                out.append("\\midrule")
        return out
    for a, lev, lab in (("0.1", "90", "tertile"), ("0.05", "95", "tertile95")):
        ken = ("Configuration & Score & \\multicolumn{3}{c}{Coverage (\\%%)} & \\multicolumn{3}{c}{Width ($^\\circ$)} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n & & mild & moderate & severe & mild & moderate & severe \\\\").replace("%%", "%")
        kid = ("Konfigurasi & Skor & \\multicolumn{3}{c}{Cakupan (\\%%)} & \\multicolumn{3}{c}{Lebar ($^\\circ$)} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n & & ringan & sedang & berat & ringan & sedang & berat \\\\").replace("%%", "%")
        tulis(lab, tabel("table*", "Coverage and Width by Severity Tertile at the %s\\%% Level" % lev, lab, "llcccccc", ken, isi("en", a), "\\scriptsize", "3pt"),
              tabel("table*", "Cakupan dan Lebar per Tertil Keparahan pada Tingkat %s\\%%" % lev, lab, "llcccccc", kid, isi("id", a), "\\scriptsize", "3pt"))


def tab_diketahui():
    B = [("diag1", "Independent, as predicted", "Saling bebas, sesuai prediksi"), ("diag04", "Independent, scale 0.4", "Saling bebas, skala 0.4"),
         ("korelasi", "Correlated corners", "Sudut vertebra berkorelasi"), ("t3", "Heavy tails ($t_3$)", "Ekor berat ($t_3$)"),
         ("donor", "Donor residuals", "Residual donor"), None,
         ("bias", "Unknown tilt bias", "Bias kemiringan tak diketahui"), ("salah_korelasi", "Correlated corners", "Sudut vertebra berkorelasi"),
         ("salah_donor", "Donor residuals", "Residual donor")]

    def isi(b):
        i = b == "id"; out = ["\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % ("Galat simulasi, skor memakai hukum yang sama" if i else "Simulated errors, score uses the same law")]
        for x in B:
            if x is None:
                out.append("\\midrule\n\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % ("Galat simulasi, skor memakai derau saling bebas" if i else "Simulated errors, score assumes independent noise")); continue
            h = x[0]
            out.append("%s & %s \\\\" % (x[1 + i], " & ".join("%s [%s, %s]" % tuple(s(z) for z in K2[l][h]["sd~maks"]) for l in LENGAN)))
        out.append("\\midrule\n\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % ("Galat nyata" if i else "Real errors"))
        out.append("%s & %s \\\\" % ("Skor derau saling bebas" if i else "Independent-noise score", " & ".join(r(K1["lengan"][l]["utama"]["rho_sd_err"]) for l in LENGAN)))
        out.append("%s & %s \\\\" % ("Skor residual donor, terskala" if i else "Donor-residual score, scaled", " & ".join(r(K1["lengan"][l]["sekunder"]["K3z_sd~err"]) for l in LENGAN)))
        out.append("%s & %s \\\\" % ("Skor residual donor, mentah" if i else "Donor-residual score, raw", " & ".join(r(K1["lengan"][l]["sekunder"]["K3r_sd~err"]) for l in LENGAN)))
        return out
    f = lambda b, cap, k: tabel("table*", cap, "known", "lccccc", "%s & %s \\\\" % (k, " & ".join(LB[b][l] for l in LENGAN)), isi(b), "\\scriptsize", "4pt")  # noqa: E731
    tulis("known", f("en", "Rank Correlation of Spread With Official-Angle Error Under Known and Real Errors", "Error law"),
          f("id", "Korelasi Peringkat Sebaran dengan Galat Sudut Resmi pada Galat yang Diketahui dan Galat Nyata", "Hukum galat"))


def tab_sensitivitas():
    V = [(SE, "asli", "Protocol analysis", "Analisis protokol"), (SEK, "asli", "Kordon reference", "Acuan Kordon"),
         "Round 1 folds (file-number groups)|Lipatan putaran pertama (kelompok nomor berkas)",
         (SEA, "asli", "Protocol analysis", "Analisis protokol"), ("tanpa_nomor_dibuang", "Unnumbered files removed", "Berkas tanpa nomor dikeluarkan"),
         ("tanpa_nomor_tunggal", "Unnumbered files as single groups", "Berkas tanpa nomor sebagai kelompok tunggal"),
         ("nomor_tanggal", "Number and date as group", "Nomor dan tanggal sebagai kelompok"), ("tanpa_kelompok_terbesar", "Largest group removed", "Kelompok terbesar dikeluarkan"),
         ("gabung_tanpa_buang", "Linked groups merged, none removed", "Kelompok bertaut digabung, tanpa pengeluaran"),
         "Round 1, images linked to training data removed|Putaran pertama, citra yang bertaut dengan data latih dikeluarkan",
         ("bersih_radiograf", "Same radiograph ($\\geq 100$ inliers)", "Radiograf yang sama ($\\geq 100$ inlier)"),
         ("bersih_pasien20", "Linked group ($\\geq 20$ inliers)", "Kelompok bertaut ($\\geq 20$ inlier)"), ("bersih_pasien12", "Linked group ($\\geq 12$ inliers)", "Kelompok bertaut ($\\geq 12$ inlier)")]

    def isi(b):
        i = b == "id"
        out = ["\\multicolumn{10}{@{}l}{\\emph{%s}} \\\\" % ("Lipatan komponen audit, dilatih ulang (K1u)" if i else "Audit-component folds, retrained (K1u)")]
        for x in V:
            if isinstance(x, str):
                out.append("\\midrule\n\\multicolumn{10}{@{}l}{\\emph{%s}} \\\\" % x.split("|")[i]); continue
            if len(x) == 3:
                x = (SEA,) + x
            src, x = x[0], x[1:]
            r_ = src["varian"][x[0]]; q = [r_["rincian"][l] for l in LENGAN]
            rg = lambda k, d, pl=True: "%s %s %s" % (s(min(k), d, pl), "sampai" if i else "to", s(max(k), d, pl))  # noqa: E731
            out.append("%s & %d & %d & %s & %s & %s & %s \\\\" % (x[1 + i], r_["n_uji"], r_["n_kelompok_uji"], " & ".join("%d/5" % r_["lolos"][h] for h in ("H1", "H2", "H3", "H4", "H5")),
                       rg([z["rho_off"] for z in q], 2), rg([z["rho_off_simultan95"][1] for z in q], 2), rg([z["MAE"] for z in q], 1, False)))
        return out
    ken = "Grouping or exclusion & Images & Groups & H1 & H2 & H3 & H4 & H5 & $\\rho_{\\mathrm{off}}$ & Upper limit & MAE ($^\\circ$) \\\\"
    kid = "Pengelompokan atau pengeluaran & Citra & Kelompok & H1 & H2 & H3 & H4 & H5 & $\\rho_{\\mathrm{off}}$ & Batas atas & MAE ($^\\circ$) \\\\"
    f = lambda c, k, b: tabel("table*", c, "sensitivity", "lccccccclll".replace("lll", "ccc"), k, [z.replace("multicolumn{10}", "multicolumn{11}") for z in isi(b)], "\\scriptsize", "4pt")  # noqa: E731
    tulis("sensitivity", f("Sensitivity of the Primary Tests to Grouping and to Linked Images", ken, "en"),
          f("Sensitivitas Uji Primer terhadap Pengelompokan dan Citra Bertaut", kid, "id"))


def tab_lantai():
    B = [("konstan|tanpa", "constant", "konstan"), ("ternormalisasi|tanpa", "propagated spread", "sebaran rambat"),
         ("ternormalisasi|2.5", "\\quad floor $2.5^\\circ$", "\\quad lantai $2.5^\\circ$"), ("ternormalisasi|p10", "\\quad floor 10th percentile", "\\quad lantai persentil ke-10"),
         ("deviasi|tanpa", "expected deviation", "deviasi harapan"), ("deviasi|2.5", "\\quad floor $2.5^\\circ$", "\\quad lantai $2.5^\\circ$"),
         ("deviasi|p10", "\\quad floor 10th percentile", "\\quad lantai persentil ke-10"), ("keparahan|tanpa", "severity-scaled", "sebanding keparahan")]

    def isi(b):
        out = []
        for l in LENGAN:
            for j, x in enumerate(B):
                sel = []
                for a in ("0.1", "0.05"):
                    v = SE["lantai"]["asli"][a][l][x[0]]
                    sel += [u(100 * v["cakupan"][0]), u(v["lebar"][0]) + " [%s, %s]" % (u(v["lebar"][1][0]), u(v["lebar"][1][1])), ru(v["lebar_klip"]),
                            "--" if j == 0 else r([v["klip-konstan"][0], v["klip-konstan_ci90"]], 1)]
                out.append("%s & %s & %s \\\\" % (LB[b][l] if j == 0 else "", x[1 + (b == "id")], " & ".join(sel)))
            if l != LENGAN[-1]:
                out.append("\\midrule")
        return out
    ken = ("Configuration & Score & \\multicolumn{4}{c}{90\\% level} & \\multicolumn{4}{c}{95\\% level} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
           + " & & cov. & width & bounded & bounded $-$ const." * 1 + " & cov. & width & bounded & bounded $-$ const. \\\\")
    kid = ("Konfigurasi & Skor & \\multicolumn{4}{c}{Tingkat 90\\%} & \\multicolumn{4}{c}{Tingkat 95\\%} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
           " & & cak. & lebar & berbatas & berbatas $-$ konst. & cak. & lebar & berbatas & berbatas $-$ konst. \\\\")
    f = lambda c, k, b: tabel("table*", c, "floor", "llcccccccc", k, isi(b), "\\scriptsize", "98304sp")  # noqa: E731
    tulis("floor", f("Scores With a Floor and Intervals Bounded to the Range of the Target Population", ken, "en"),
          f("Skor Berlantai dan Interval yang Dibatasi pada Rentang Populasi Sasaran", kid, "id"))


def tab_ekuivalensi():
    def isi(b):
        out = []
        for l in LENGAN:
            sel = []
            for a in ("0.1", "0.05"):
                e = SE["ekuivalensi"][a][l]; k = SE["lantai"]["asli"][a][l]["keparahan|tanpa"]
                sel += [r([e["T"], e["ci90"]], 1), r([k["klip-konstan"][0], k["klip-konstan_ci90"]], 1)]
            out.append("%s & %s \\\\" % (LB[b][l], " & ".join(sel)))
        return out
    f = lambda c, k, b: tabel("table*", c, "equivalence", "lcccc", k, isi(b))  # noqa: E731
    tulis("equivalence", f("Severity-Scaled Minus Constant Width With 90\\% Intervals",
                           " & \\multicolumn{2}{c}{90\\% level} & \\multicolumn{2}{c}{95\\% level} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nConfiguration & unbounded ($^\\circ$) & bounded ($^\\circ$) & unbounded ($^\\circ$) & bounded ($^\\circ$) \\\\", "en"),
          f("Lebar Sebanding Keparahan Dikurangi Lebar Konstan dengan Interval 90\\%",
            " & \\multicolumn{2}{c}{Tingkat 90\\%} & \\multicolumn{2}{c}{Tingkat 95\\%} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nKonfigurasi & tanpa batas ($^\\circ$) & berbatas ($^\\circ$) & tanpa batas ($^\\circ$) & berbatas ($^\\circ$) \\\\", "id"))


def tab_terpisah():
    B = [("diag1", "Independent, as predicted", "Saling bebas, sesuai prediksi"), ("diag04", "Independent, scale 0.4", "Saling bebas, skala 0.4"),
         ("korelasi", "Correlated corners", "Sudut vertebra berkorelasi"), ("t3", "Heavy tails ($t_3$)", "Ekor berat ($t_3$)"),
         ("donor", "Donor residuals", "Residual donor"), None, ("salah_donor", "Donor residuals", "Residual donor")]

    def isi(b):
        i = b == "id"; out = ["\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % ("Skor memakai hukum yang sama" if i else "Score uses the same law")]
        for x in B:
            if x is None:
                out.append("\\midrule\n\\multicolumn{6}{@{}l}{\\emph{%s}} \\\\" % ("Skor memakai derau saling bebas" if i else "Score assumes independent noise")); continue
            out.append("%s & %s \\\\" % (x[1 + i], " & ".join("%s [%s, %s]" % tuple(s(z) for z in K2C[l][x[0]]["rho"]) for l in LENGAN)))
        return out
    f = lambda b, cap, k: tabel("table*", cap, "separate", "lccccc", "%s & %s \\\\" % (k, " & ".join(LB[b][l] for l in LENGAN)), isi(b), "\\scriptsize", "4pt")  # noqa: E731
    tulis("separate", f("en", "Known Truth With Separate Generators and Disjoint Donor Pools", "Error law"),
          f("id", "Kebenaran Diketahui dengan Pembangkit Terpisah dan Kumpulan Donor yang Saling Lepas", "Hukum galat"))


def tab_faktorial():
    B = [("penuh", "Bias and dependence", "Bias dan dependensi"), ("terpusat", "Dependence only", "Dependensi saja"),
         ("acak", "Bias only", "Bias saja"), ("terpusat_acak", "Neither", "Tidak keduanya"), None,
         ("efek_bias", "Effect of bias", "Efek bias"), ("efek_dependensi", "Effect of dependence", "Efek dependensi")]

    def isi(b):
        i = b == "id"; d = K2E["asli"]
        out = ["%s & %s \\\\" % ("Derau saling bebas" if i else "Independent noise",
                                   " & ".join(r(K1["lengan"][l]["utama"]["rho_sd_err"]) for l in LENGAN))]
        for x in B:
            if x is None:
                out.append("\\midrule"); continue
            out.append("%s & %s \\\\" % (x[1 + i], " & ".join(r(d[l][x[0]] if x[0].startswith("efek") else d[l][x[0]]["rho"]) for l in LENGAN)))
        return out
    f = lambda b, cap, k: tabel("table*", cap, "factorial", "lccccc", "%s & %s \\\\" % (k, " & ".join(LB[b][l] for l in LENGAN)), isi(b), "\\scriptsize", "4pt")  # noqa: E731
    tulis("factorial", f("en", "Donor-Residual Scores Separating Shared Bias From Dependence", "Noise in the score"),
          f("id", "Skor Residual Donor yang Memisahkan Bias Bersama dari Dependensi", "Derau pada skor"))


def tab_skor_interval():
    B = [("konstan", "constant", "konstan"), ("ternormalisasi", "propagated spread", "sebaran rambat"), ("pasangan_tetap", "fixed pair", "pasangan tetap"),
         ("deviasi", "expected deviation", "deviasi harapan"), ("keparahan", "severity-scaled", "sebanding keparahan")]

    def isi(b):
        out = []
        for l in LENGAN:
            for j, x in enumerate(B):
                sel = []
                for a in ("0.1", "0.05"):
                    v = K2D["asli"][a][l][x[0]]
                    sel += [u(v["skor_interval"][0]), "--" if j == 0 else r([v["skor_interval-konstan"]["T"], v["skor_interval-konstan"]["ci90"]], 1),
                            u(v["lebar_cakupan_sama"][0]), "--" if j == 0 else r([v["lebar_cakupan_sama-konstan"]["T"], v["lebar_cakupan_sama-konstan"]["ci90"]], 1)]
                out.append("%s & %s & %s \\\\" % (LB[b][l] if j == 0 else "", x[1 + (b == "id")], " & ".join(sel)))
            if l != LENGAN[-1]:
                out.append("\\midrule")
        return out
    ken = ("Configuration & Score & \\multicolumn{4}{c}{90\\% level} & \\multicolumn{4}{c}{95\\% level} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
           " & & IS & IS $-$ const. & matched & matched $-$ const. & IS & IS $-$ const. & matched & matched $-$ const. \\\\")
    kid = ("Konfigurasi & Skor & \\multicolumn{4}{c}{Tingkat 90\\%} & \\multicolumn{4}{c}{Tingkat 95\\%} \\\\\n\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
           " & & IS & IS $-$ konst. & disamakan & disamakan $-$ konst. & IS & IS $-$ konst. & disamakan & disamakan $-$ konst. \\\\")
    f = lambda c, k, b: tabel("table*", c, "score", "llcccccccc", k, isi(b), "\\scriptsize", "98304sp")  # noqa: E731
    tulis("score", f("Interval Score and Width at Matched Coverage", ken, "en"),
          f("Skor Interval dan Lebar pada Cakupan yang Disamakan", kid, "id"))


def tab_spinal():
    """Spinal-AI2024 subset 5: n citra sintetis, bootstrap citra, Holm atas 20 uji."""
    def isi(b):
        i = b == "id"; out = []
        for l in LENGAN:
            v = SP["lengan"][l]; c = v["konformal"]["0.1"]; U = SP["uji"]
            ph = lambda h: s(U[h][l]["T"], 1 if h == "H4" else 2) + ("$^{\\ast}$" if U[h][l]["p_holm20"] < .05 else "")  # noqa: E731
            out.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
                LB[b][l], u(v["MAE"]), s(v["sd~err"][0]), s(v["bench"][0]), ph("H1"), ph("H3"), ph("H4"), ph("H5"),
                u(100 * c["konstan"]["cakupan"][0]), u(100 * c["ternormalisasi"]["cakupan"][0]),
                u(c["konstan"]["skor_interval"][0]), u(c["ternormalisasi"]["skor_interval"][0])))
        return out
    ken = (" & MAE & & & \\multicolumn{4}{c}{Effect} & \\multicolumn{2}{c}{90\\% coverage (\\%)} & \\multicolumn{2}{c}{Interval score} \\\\\n"
           "\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}\\cmidrule(l){11-12}\nConfiguration & ($^\\circ$) & $\\rho_{\\mathrm{off}}$ & benchmark & H1 & H3 & H4 ($^\\circ$) & H5 & const. & norm. & const. & norm. \\\\")
    kid = (" & MAE & & & \\multicolumn{4}{c}{Efek} & \\multicolumn{2}{c}{Cakupan 90\\% (\\%)} & \\multicolumn{2}{c}{Skor interval} \\\\\n"
           "\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}\\cmidrule(l){11-12}\nKonfigurasi & ($^\\circ$) & $\\rho_{\\mathrm{off}}$ & tolok ukur & H1 & H3 & H4 ($^\\circ$) & H5 & konst. & tern. & konst. & tern. \\\\")
    f = lambda c, k, b: tabel("table*", c, "spinal", "lccccccccccc", k, isi(b), "\\footnotesize", "4pt")  # noqa: E731
    tulis("spinal", f("External Synthetic Test on Spinal-AI2024 Subset 5", ken, "en"),
          f("Uji Eksternal Sintetis pada Spinal-AI2024 Subset 5", kid, "id"))


def tab_baca_ulang():
    """Bagian galat besar yang tertangkap pada anggaran 10/20/30% (scripts/k4_baca_ulang.py)."""
    sel = lambda v: "\\begin{tabular}[c]{@{}c@{}}$%.1f$\\\\{}[$%.1f$, $%.1f$]\\end{tabular}" % (100 * v[0], 100 * v[1][0], 100 * v[1][1])  # noqa: E731

    def isi(b):
        out = []
        for l in LENGAN:
            d = K4["lengan"][l]
            out.append("%s & $%.1f$ & %s \\\\" % (LB[b][l], 100 * d["0.2"]["prevalensi"]["prevalensi10"][0], " & ".join(
                "%s & %s & $%.1f$" % (sel(d[a]["sd"]["tangkap10"]), sel(d[a]["yh"]["tangkap10"]), 100 * d[a]["err"]["tangkap10"][0])
                for a in ("0.1", "0.2", "0.3"))))
        return out
    gr = "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\n"
    ken = (" & Errors & \\multicolumn{3}{c}{10\\% re-read} & \\multicolumn{3}{c}{20\\% re-read} & \\multicolumn{3}{c}{30\\% re-read} \\\\\n" + gr +
           "Configuration & $> 10^\\circ$ (\\%)" + " & spread & predicted & perfect" * 3 + " \\\\")
    kid = (" & Galat & \\multicolumn{3}{c}{10\\% dibaca ulang} & \\multicolumn{3}{c}{20\\% dibaca ulang} & \\multicolumn{3}{c}{30\\% dibaca ulang} \\\\\n" + gr +
           "Konfigurasi & $> 10^\\circ$ (\\%)" + " & sebaran & prediksi & sempurna" * 3 + " \\\\")
    f = lambda c, k, b: tabel("table*", c, "review", "lcccccccccc", k, isi(b), "\\footnotesize", "5pt")  # noqa: E731
    tulis("review", f("Large Errors Found by Re-Reading the Highest-Scored Images", ken, "en"),
          f("Galat Besar yang Ditemukan dengan Membaca Ulang Citra Berskor Tertinggi", kid, "id"), hanya_daj=True)


def gbr_rantai(nm=NAMA, akhir=""):
    L = K1["lengan"]
    baris = [("propagated spread, fixed pair", lambda l: (L[l]["utama"]["rho_tetap_err_t"], L[l]["utama"]["benchmark_tetap"][0])),
             ("oracle $|e|$, fixed pair", lambda l: (L[l]["sekunder"]["oracle_tetap~err_t"], None)),
             ("donor residuals, fixed pair", lambda l: (L[l]["sekunder"]["K3z_tetap~err_t"], None)),
             ("propagated spread, official angle", lambda l: (L[l]["utama"]["rho_sd_err"], L[l]["utama"]["benchmark"][0])),
             ("oracle $|e|$, official angle", lambda l: (L[l]["sekunder"]["oracle~err"], None)),
             ("donor residuals, official angle", lambda l: (L[l]["sekunder"]["K3z_sd~err"], None)),
             ("predicted angle, official angle", lambda l: (L[l]["utama"]["rho_yhat_err"], None))]
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); n = len(baris)
    for i, (lab, f) in enumerate(baris):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - .5, y + .5, color="#f1f0ed", lw=0, zorder=0)
        for o, l in enumerate(LENGAN):
            (t, ci), b = f(l); yy = y - (o - 2) * .15
            ax.plot(ci, [yy, yy], color=WARNA[l], lw=1.1, zorder=2)
            ax.plot(t, yy, PENANDA[l], color=WARNA[l], ms=4.5, mec="white", mew=.5, zorder=3, label=nm[l] if i == 0 else None)
            if b is not None:
                ax.plot([b, b], [yy - .06, yy + .06], color=TINTA2, lw=1.4, zorder=4)
    ax.plot([], [], "|", color=TINTA2, ms=7, mew=1.4, label="model benchmark")
    ax.axvline(0, color=TINTA2, lw=.8, zorder=1); ax.set_yticks(range(n)); ax.set_yticklabels([b[0] for b in baris][::-1])
    ax.set_xlabel(r"Spearman $\rho$ with the $|$error$|$ of the named angle"); ax.set_ylim(-.6, n - .4)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.4, -.16), ncol=3); fig.tight_layout(); simpan(fig, "dx-k1-rantai" + akhir)


def gbr_dosis():
    fig, ax = plt.subplots(2, 5, figsize=(7.16, 3.5), sharex=True, sharey="row")
    gaya = [("sigma", "rho_%s", "#2a78d6", "-", "o", "predicted $\\hat\\sigma$, official"), ("sigma", "rho_%s_tb", "#2a78d6", "--", "o", "predicted $\\hat\\sigma$, unbounded"),
            ("konstan", "rho_%s", "#eb6834", "-", "s", "constant $\\sigma$, official"), ("konstan", "rho_%s_tb", "#eb6834", "--", "s", "constant $\\sigma$, unbounded")]
    for c, l in enumerate(LENGAN):
        for b, q in enumerate(("sev", "err")):
            a = ax[b, c]
            for p, k, w, g, m, lab in gaya:
                d = DO[l][p]
                a.plot([x["k"] for x in d], [x[k % q] for x in d], g + m, color=w, lw=1.3, ms=3, mfc=w if g == "-" else "white", label=lab)
            a.axhline(0, color=TINTA2, lw=.7, zorder=0); a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
        ax[0, c].set_title("(%s) %s" % ("abcde"[c], {"dasar": "Reference", "plafon": "Capped", "p-resnet": "ResNet-50", "m-dropout": "MC dropout", "m-ensemble": "Ensemble"}[l]), loc="left", fontsize=7.5)
        ax[1, c].set_xlabel("sampling scale $k$")
    ax[0, 0].set_ylabel(r"$\rho$(spread, severity)"); ax[1, 0].set_ylabel(r"$\rho$(spread, $|$error$|$)"); ax[1, 0].set_ylim(-.75, .4)
    h, lab = ax[0, 0].get_legend_handles_labels(); fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.04))
    fig.tight_layout(rect=(0, .04, 1, 1)); simpan(fig, "dx-k1-dosis")


def gbr_tertil(nm=NAMA, akhir=""):
    P = [("(a) s.d., official\nangle (°)", "sd_tertil", 1, (0, 16)), ("(b) s.d., fixed\npair (°)", "tetap_tertil", 1, (0, 16)),
         ("(c) samples that\nchange pair (%)", "ganti_tertil", 100, (60, 100)), ("(d) sample mean minus\nprediction (°)", "inflasi_tertil", 1, (0, 35)),
         ("(e) prediction minus\nreference (°)", "galat_bertanda_tertil", 1, (-12, 4)), ("(f) $|$error$|$, official\nangle (°)", "err_tertil", 1, (0, 14))]
    fig, ax = plt.subplots(1, 6, figsize=(7.16, 2.1), sharex=True)
    for a, (j, k, f, yl) in zip(ax, P):
        for l in LENGAN:
            a.plot(range(3), [f * x for x in K1["lengan"][l]["deskriptif"][k]], "-" + PENANDA[l], color=WARNA[l], lw=1.6, ms=4, mec="white", mew=.5, label=nm[l])
        a.set_title(j, loc="left", fontsize=6.3); a.set_ylim(*yl); a.set_xticks(range(3)); a.set_xticklabels(("mild", "mod.", "sev."), fontsize=6.5)
        a.grid(axis="y", color=GRID, lw=.5); a.set_axisbelow(True)
    ax[4].axhline(0, color=TINTA2, lw=.7)
    h, lab = ax[0].get_legend_handles_labels(); fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(.5, -.07))
    fig.tight_layout(rect=(0, .05, 1, 1), w_pad=.4); simpan(fig, "dx-k1-tertil" + akhir)


if __name__ == "__main__":
    tab_primer(K1A["primer"], "round1", ("Primary Hypotheses in Round 1 (File-Number Folds): Effects, Simultaneous 95\\% Intervals, and Holm-Adjusted (Raw) \\textit{P} Values",
                                         "Hipotesis Primer pada Putaran Pertama (Lipatan Nomor Berkas): Efek, Interval Simultan 95\\%, dan Nilai \\textit{P} Terkoreksi Holm (Mentah)"))
    tab_adaptif(); tab_primer(); tab_konformal(); tab_tertil(); tab_diketahui(); tab_sensitivitas(); tab_lantai(); tab_ekuivalensi()
    tab_terpisah(); tab_faktorial(); tab_skor_interval(); tab_spinal(); tab_baca_ulang()
    gbr_rantai(); gbr_dosis(); gbr_tertil()
    gbr_rantai(LB["en"], "-daj"); gbr_tertil(LB["en"], "-daj")   # legenda = nama konfigurasi di tabel (versi DAJ)
