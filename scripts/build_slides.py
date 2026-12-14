"""Bangun presentasi PPTX dari temuan yang sudah terverifikasi.

Jalankan:
    python scripts/build_slides.py

Keluaran: results/presentasi-skoliosis.pptx

Seluruh angka di deck ini berasal dari `docs/` dan `results/eda/eda-report.md`,
yang dihitung dari data terunduh. Gambar diambil dari `results/eda/*.png`
(dibangkitkan `scripts/explore_data.py`). Tidak ada angka yang ditulis tangan
tanpa sumber.

Butuh: python-pptx
"""
from __future__ import annotations

import os
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "eda"
# Path keluaran dapat ditimpa lewat env SLIDES_OUT -- berguna kalau berkas
# aslinya sedang dibuka PowerPoint (Windows mengunci berkas yang terbuka).
OUT = Path(os.environ.get("SLIDES_OUT")
           or ROOT / "results" / "presentasi-skoliosis.pptx")

W, H = 13.333, 7.5  # 16:9

# ------------------------------------------------------------------ palet
BIRU = RGBColor(0x1F, 0x4E, 0x79)
BIRU_MUDA = RGBColor(0x37, 0x69, 0x9B)   # sama dengan warna grafik
GELAP = RGBColor(0x1A, 0x1A, 0x1A)
ABU = RGBColor(0x5A, 0x5A, 0x5A)
MERAH = RGBColor(0xC0, 0x39, 0x2B)
HIJAU = RGBColor(0x2E, 0x7D, 0x32)
KUNING = RGBColor(0xB7, 0x79, 0x0A)
PUTIH = RGBColor(0xFF, 0xFF, 0xFF)
LATAR_ABU = RGBColor(0xF4, 0xF6, 0xF8)

FONT = "Segoe UI"

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
KOSONG = prs.slide_layouts[6]


# ------------------------------------------------------------- pembantu
def slide():
    return prs.slides.add_slide(KOSONG)


def kotak(s, l, t, w, h, isi="", ukuran=14, tebal=False, warna=GELAP,
          rata=PP_ALIGN.LEFT, spasi=1.0, jangkar=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = jangkar
    p = tf.paragraphs[0]
    p.alignment = rata
    p.line_spacing = spasi
    r = p.add_run()
    r.text = isi
    r.font.size = Pt(ukuran)
    r.font.bold = tebal
    r.font.color.rgb = warna
    r.font.name = FONT
    return tf


def persegi(s, l, t, w, h, warna, transparan=False):
    from pptx.enum.shapes import MSO_SHAPE
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t),
                            Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = warna
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def judul(s, teks, sub=""):
    """Kepala slide standar: garis aksen + judul (+ subjudul)."""
    persegi(s, 0.6, 0.52, 0.09, 0.52, BIRU_MUDA)
    kotak(s, 0.85, 0.45, W - 1.6, 0.62, teks, 27, True, BIRU)
    if sub:
        kotak(s, 0.85, 1.06, W - 1.6, 0.42, sub, 13, False, ABU)
    return 1.62 if sub else 1.32


def poin(s, l, t, w, butir, ukuran=14, jarak=0.42):
    """Daftar butir sederhana. `butir` = list of (teks, warna, tebal)."""
    y = t
    for b in butir:
        teks, warna, tebal = (b + (GELAP, False))[:3] if isinstance(b, tuple) else (b, GELAP, False)
        if teks == "":
            y += jarak * 0.45
            continue
        kotak(s, l, y, 0.22, jarak, "•", ukuran, False, BIRU_MUDA)
        tf = kotak(s, l + 0.26, y, w - 0.26, jarak, teks, ukuran, tebal, warna, spasi=1.05)
        baris = max(1, int(len(teks) / (w * 8.6)) + 1)
        y += jarak * baris * 0.92
    return y


def gambar(s, nama, l, t, w, h):
    """Sisipkan PNG, pas di dalam kotak (l,t,w,h), rasio dipertahankan."""
    p = FIG / nama
    if not p.exists():
        kotak(s, l, t + h / 2, w, 0.4, "[gambar belum dibangkitkan: %s]" % nama,
              11, False, MERAH, PP_ALIGN.CENTER)
        return
    im = Image.open(p)
    r = im.width / im.height
    gw, gh = w, w / r
    if gh > h:
        gh, gw = h, h * r
    s.shapes.add_picture(str(p), Inches(l + (w - gw) / 2), Inches(t + (h - gh) / 2),
                         Inches(gw), Inches(gh))


def tabel(s, l, t, w, data, lebar_kolom=None, ukuran=11, tinggi_baris=0.34,
          sorot=None):
    """Tabel sederhana. data[0] = header. `sorot` = set indeks baris ditebalkan."""
    nb, nk = len(data), len(data[0])
    sh = s.shapes.add_table(nb, nk, Inches(l), Inches(t), Inches(w),
                            Inches(tinggi_baris * nb)).table
    if lebar_kolom:
        for i, lk in enumerate(lebar_kolom):
            sh.columns[i].width = Inches(lk)
    sorot = sorot or set()
    for i, baris in enumerate(data):
        sh.rows[i].height = Inches(tinggi_baris)
        for j, sel in enumerate(baris):
            c = sh.cell(i, j)
            c.text = str(sel)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = Inches(0.08)
            c.margin_right = Inches(0.06)
            c.margin_top = Inches(0.02)
            c.margin_bottom = Inches(0.02)
            # Sel berisi "\n" menjadi BEBERAPA paragraf. Kalau hanya
            # paragraphs[0] yang diatur, baris kedua dan seterusnya tetap
            # memakai ukuran bawaan 18pt dan tampilannya berantakan.
            for pr in c.text_frame.paragraphs:
                pr.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                pr.line_spacing = 1.0
                for r in pr.runs:
                    r.font.size = Pt(ukuran)
                    r.font.name = FONT
                    r.font.bold = (i == 0) or (i in sorot)
                    r.font.color.rgb = PUTIH if i == 0 else GELAP
            c.fill.solid()
            c.fill.fore_color.rgb = BIRU if i == 0 else (
                LATAR_ABU if i % 2 else PUTIH)
    return t + tinggi_baris * nb


def catatan(s, teks, t=None, warna=KUNING):
    """Kotak catatan penekanan di bagian bawah slide."""
    t = t if t is not None else H - 1.15
    persegi(s, 0.75, t, W - 1.5, 0.62, LATAR_ABU)
    persegi(s, 0.75, t, 0.055, 0.62, warna)
    kotak(s, 0.95, t + 0.09, W - 1.9, 0.46, teks, 12, False, GELAP,
          jangkar=MSO_ANCHOR.MIDDLE)


def nomor(s, n, total):
    kotak(s, W - 1.5, H - 0.52, 1.0, 0.3, "%d / %d" % (n, total), 10, False,
          ABU, PP_ALIGN.RIGHT)


# =========================================================== 1. JUDUL
s = slide()
persegi(s, 0, 0, W, H, BIRU)
persegi(s, 0, H - 2.1, W, 2.1, RGBColor(0x18, 0x3E, 0x60))
kotak(s, 1.0, 1.85, W - 2.0, 1.6,
      "Estimasi Sudut Cobb Ringan\ndengan Kuantifikasi Ketidakpastian", 40, True, PUTIH,
      spasi=1.15)
persegi(s, 1.0, 3.62, 2.2, 0.055, RGBColor(0x7F, 0xB3, 0xE0))
kotak(s, 1.0, 3.95, W - 2.0, 0.9,
      "Untuk konteks skrining di fasilitas kesehatan dengan sumber daya terbatas",
      16, False, RGBColor(0xCF, 0xE2, 0xF3))
kotak(s, 1.0, H - 1.7, W - 2.0, 0.42, "[Nama]  —  [NIM]", 15, True, PUTIH)
kotak(s, 1.0, H - 1.25, W - 2.0, 0.42, "Institut Teknologi Sumatera", 13, False,
      RGBColor(0xAF, 0xC9, 0xE3))
kotak(s, W - 4.2, H - 1.25, 3.4, 0.42, "2026", 13, False,
      RGBColor(0xAF, 0xC9, 0xE3), PP_ALIGN.RIGHT)

# =========================================================== 2. ISI
s = slide()
y = judul(s, "Alur Presentasi")
kiri = [("1.  Latar belakang dan kesenjangan", BIRU, True),
        ("2.  Sumber data — tiga dataset", BIRU, True),
        ("3.  Spesifikasi dan kualitas anotasi", BIRU, True),
        ("4.  Format data: tiga jebakan", BIRU, True)]
kanan = [("5.  Validasi modul geometri", BIRU, True),
         ("6.  Tiga temuan dari eksplorasi", BIRU, True),
         ("7.  Research gap", BIRU, True),
         ("8.  Kontribusi dan rencana", BIRU, True)]
poin(s, 1.1, y + 0.3, 5.4, kiri, 17, 0.72)
poin(s, 7.0, y + 0.3, 5.4, kanan, 17, 0.72)
catatan(s, "Seluruh angka dalam deck ini dihitung dari data yang sudah diunduh, "
           "dapat diulang dengan  python scripts/explore_data.py", H - 1.3)

# =========================================================== 3. MASALAH
s = slide()
y = judul(s, "Masalah", "Sudut Cobb: ukuran baku keparahan skoliosis")
poin(s, 0.95, y + 0.15, 11.6, [
    "Skoliosis adalah deviasi lateral tulang belakang. Keparahannya dinilai lewat "
    "sudut Cobb pada citra X-ray tampak anterior-posterior.",
    "Pengukuran manual lambat, dan yang lebih penting: tidak konsisten antar-pengamat.",
    "",
    ("Variabilitas antar-pengamat sekitar 5 derajat — dan ini bukan dugaan.", MERAH, True),
], 15)
tabel(s, 0.95, y + 2.15, 11.4, [
    ["Sumber primer", "Tahun", "Yang diukur"],
    ["Morrissy dkk., J Bone Joint Surg Am", "1990", "Galat intrinsik pengukuran sudut Cobb"],
    ["Carman dkk., J Bone Joint Surg Am", "1990", "Variasi intra- dan antar-pengamat"],
    ["Pruijs dkk., Skeletal Radiology", "1994", "Variasi pengukuran sudut Cobb"],
    ["Gstoettner dkk., European Spine Journal", "2007", "Manual vs digital — era digital"],
], [4.9, 1.2, 5.3], 12)
catatan(s, "Keempatnya sumber primer, bukan sekunder — DOI seluruhnya terverifikasi resolve.")

# =========================================================== 4. KESENJANGAN
s = slide()
y = judul(s, "Kesenjangan", "Model mengeluarkan satu angka, tanpa memberi tahu kapan angka itu meragukan")
persegi(s, 0.95, y + 0.2, 5.5, 2.5, LATAR_ABU)
kotak(s, 1.2, y + 0.45, 5.0, 0.4, "Yang lazim dilakukan", 15, True, ABU)
kotak(s, 1.2, y + 0.95, 5.0, 1.2, "\"Sudut Cobb = 44°\"", 30, True, GELAP)
kotak(s, 1.2, y + 1.95, 5.0, 0.5, "Titik tunggal. Tidak ada interval.", 13, False, ABU)

persegi(s, 6.85, y + 0.2, 5.5, 2.5, RGBColor(0xE8, 0xF2, 0xE9))
kotak(s, 7.1, y + 0.45, 5.0, 0.4, "Yang seharusnya", 15, True, HIJAU)
kotak(s, 7.1, y + 0.95, 5.0, 1.2, "\"44° ± 6°\"", 30, True, HIJAU)
kotak(s, 7.1, y + 1.95, 5.0, 0.5, "Interval terkalibrasi.", 13, False, HIJAU)

poin(s, 0.95, y + 3.0, 11.5, [
    ("Ambang keputusan klinis itu tajam: 10° memisahkan normal dari skoliosis, "
     "45° salah satu ambang pertimbangan operasi.", GELAP, False),
    ("Di fasilitas terbatas tidak selalu ada radiolog untuk memeriksa ulang — "
     "justru di situ model perlu tahu kapan ia tidak tahu.", GELAP, False),
], 14)

# =========================================================== 5. POSISI
s = slide()
y = judul(s, "Posisi Proyek", "Dua sumbu yang bukan akurasi")
persegi(s, 0.95, y + 0.25, 5.5, 1.9, BIRU)
kotak(s, 1.25, y + 0.5, 5.0, 0.5, "1.  Ketidakpastian terkalibrasi", 18, True, PUTIH)
kotak(s, 1.25, y + 1.05, 5.0, 0.9, "Model melaporkan interval, bukan titik", 14,
      False, RGBColor(0xCF, 0xE2, 0xF3))
persegi(s, 6.85, y + 0.25, 5.5, 1.9, BIRU_MUDA)
kotak(s, 7.15, y + 0.5, 5.0, 0.5, "2.  Ringan secara komputasi", 18, True, PUTIH)
kotak(s, 7.15, y + 1.05, 5.0, 0.9, "Dapat berjalan pada CPU biasa", 14, False,
      RGBColor(0xDF, 0xEA, 0xF6))
poin(s, 0.95, y + 2.5, 11.5, [
    ("Proyek ini TIDAK mengejar state-of-the-art akurasi.", MERAH, True),
    "Bidang ini sudah padat sejak 2019. Peluang mengalahkan SOTA secara meyakinkan "
    "dalam waktu terbatas sangat kecil.",
    "Kontribusinya sengaja diletakkan pada sumbu berbeda, sehingga tidak bergantung "
    "pada mengalahkan siapa pun.",
], 14)

# =========================================================== 6. SUMBER DATA
s = slide()
y = judul(s, "Sumber Data", "Tiga sumber, tidak satu pun membutuhkan token")
tabel(s, 0.85, y + 0.15, 11.6, [
    ["Dataset", "Peran", "Isi", "Status"],
    ["AASCE MICCAI 2019 (mirror Kaggle)", "Utama", "481 citra + anotasi", "Terunduh"],
    ["Anotasi terkurasi Kordon (Zenodo)", "Kualitas label", "609 XML, tanpa citra", "5 MD5 cocok"],
    ["Spinal-AI2024 (GitHub)", "Pelengkap", "20.000 citra sintetis", "Terunduh"],
], [4.5, 2.0, 2.9, 2.2], 12, 0.42)
persegi(s, 0.85, y + 2.05, 11.6, 1.55, RGBColor(0xFC, 0xEF, 0xEF))
persegi(s, 0.85, y + 2.05, 0.06, 1.55, MERAH)
kotak(s, 1.1, y + 2.2, 11.1, 0.4, "Sumber resmi dataset ini sudah mati", 15, True, MERAH)
kotak(s, 1.1, y + 2.62, 11.1, 0.9,
      "SpineWeb (spineweb.digitalimaginggroup.ca) tidak lagi resolve DNS. Halaman AASCE "
      "Grand Challenge masih hidup tetapi hanya mengarah ke SpineWeb. Dataset acuan hampir "
      "seluruh literatur bidang ini tidak lagi dapat diunduh dari sumber resminya.", 12.5,
      False, GELAP)
catatan(s, "Mirror pihak ketiga divalidasi, bukan dipercaya: statistik keparahan dicocokkan, "
           "dan 481 nama berkas cocok 1:1 dengan anotasi Zenodo yang independen.")

# =========================================================== 7. SPESIFIKASI
s = slide()
y = judul(s, "Spesifikasi Dataset AASCE", "Dihitung ulang dari 481 berkas, bukan disalin dari literatur")
tabel(s, 0.85, y + 0.1, 5.6, [
    ["Besaran", "Min", "Median", "Maks"],
    ["Lebar (px)", "355", "854", "1427"],
    ["Tinggi (px)", "973", "2360", "3755"],
    ["Rasio tinggi/lebar", "1,78", "2,69", "4,34"],
], [2.3, 1.1, 1.1, 1.1], 11.5, 0.36)
poin(s, 0.85, y + 1.7, 5.7, [
    "17 vertebra: T1–T12 dan L1–L5",
    "4 landmark per vertebra = 68 titik",
    ("474 dari 481 citra berukuran unik", BIRU, True),
], 13, 0.44)
gambar(s, "01-distribusi-ukuran.png", 6.55, y + 0.05, 5.95, 3.3)
catatan(s, "Rasio aspek 1,78–4,34. Resize paksa ke ukuran tetap mendistorsi rasio ini, "
           "dan distorsi rasio aspek MENGUBAH sudut — rerata 22,7°, maksimum 44,6°.",
        H - 1.55, MERAH)

# =========================================================== 8. CONTOH ANOTASI
s = slide()
y = judul(s, "Anotasi: 68 Landmark per Citra", "Contoh — kategori sedang (30–45°)")
gambar(s, "03-overlay-3-sedang.png", 0.9, y - 0.15, 6.0, 5.5)
poin(s, 7.3, y + 0.35, 5.2, [
    "Kotak hijau: 17 badan vertebra, berlabel T1 sampai L5",
    "Titik merah: 68 landmark sudut",
    "Garis kuning putus-putus: dua endplate yang membentuk sudut Cobb utama",
    "",
    ("Hitungan: 41,1° / 14,6° / 40,2°", BIRU, True),
    ("Ground truth: 41,1° / 14,6° / 40,1°", HIJAU, True),
], 13.5, 0.5)

# =========================================================== 9. KEPARAHAN
s = slide()
y = judul(s, "Distribusi Keparahan", "Dihitung ulang dari angles.csv, 481 citra latih")
tabel(s, 1.6, y + 0.35, 10.1, [
    ["Kategori", "Jumlah", "Persen", "Rerata sudut maks"],
    ["Tidak skoliosis (< 10°)", "18", "3,7 %", "8,46°"],
    ["Ringan (10–30°)", "155", "32,2 %", "21,32°"],
    ["Sedang (30–45°)", "157", "32,6 %", "37,57°"],
    ["Berat (> 45°)", "151", "31,4 %", "61,44°"],
], [4.0, 1.8, 1.9, 2.4], 13, 0.46, sorot={1})
catatan(s, "Kelas \"tidak skoliosis\" hanya 18 citra dari 481. Klasifikasi keparahan di atas "
           "dataset ini akan sangat timpang. Untuk regresi sudut dampaknya lebih ringan, "
           "tetapi tetap harus disebut.", H - 1.7, MERAH)

# =========================================================== 10. KUALITAS ANOTASI
s = slide()
y = judul(s, "Kualitas Anotasi", "Angka yang jarang disebut orang")
tabel(s, 0.9, y + 0.15, 5.7, [
    ["Nilai", "Latih (481)", "Uji resmi (127)"],
    ["good", "298  (62 %)", "65  (51 %)"],
    ["medium", "81  (17 %)", "15  (12 %)"],
    ["bad", "102  (21 %)", "47  (37 %)"],
], [1.7, 2.0, 2.0], 12, 0.4, sorot={3})
kotak(s, 0.9, y + 1.9, 5.7, 0.9,
      "21 % data latih dan 37 % data uji resmi beranotasi buruk. Sebagian besar paper "
      "melatih di atas anotasi ini tanpa menyebutkannya.", 13, True, MERAH)
kotak(s, 6.9, y + 0.1, 5.5, 0.4, "Tapi jangan menyaring dengan kolom itu", 14, True, BIRU)
tabel(s, 6.9, y + 0.6, 5.5, [
    ["", "Layak latih", "Tidak layak"],
    ["good", "298", "0"],
    ["medium", "56", "25"],
    ["bad", "74", "28"],
    ["total", "428", "53"],
], [1.7, 1.9, 1.9], 12, 0.36, sorot={4})
kotak(s, 6.9, y + 2.5, 5.5, 0.9,
      "74 citra ber-anotasi bad tetap LAYAK karena sudah diperbaiki; 25 citra medium "
      "justru TIDAK layak. Pakai kolom Suitable for training.", 12.5, False, GELAP)

# =========================================================== 11. JEBAKAN FORMAT
s = slide()
y = judul(s, "Tiga Jebakan Format", "Ketiganya diam: pipeline tetap jalan, angka tetap keluar, hasilnya salah")
data = [
    ["#", "Jebakan", "Akibat kalau terlewat"],
    ["1", "landmarks.csv BUKAN pasangan (x,y) berselang-seling.\n"
          "Kolom 1–68 seluruh x, kolom 69–136 seluruh y",
     "Koordinat tampak masuk akal\n(semua di [0,1]) tapi salah tempat"],
    ["2", "x dinormalisasi terhadap LEBAR, y terhadap TINGGI —\n"
          "satuannya tidak sebanding",
     "Sudut utama bergeser\nrerata 22,7°, maksimum 44,6°"],
    ["3", "Urutan sudut berbeda antar sumber:\n"
          "asli TL,TR,BL,BR — terkurasi TL,TR,BR,BL",
     "Kedua sisi vertebra jatuh ke titik\npusat yang sama; sudut jadi sampah"],
]
tabel(s, 0.85, y + 0.25, 11.6, data, [0.5, 6.5, 4.6], 11.5, 0.95)
catatan(s, "Ketiganya tidak terdokumentasi di dataset aslinya — ditemukan lewat verifikasi "
           "silang antara dua sumber anotasi. Rincian: docs/landmark-format.md")

# =========================================================== 12. VALIDASI
s = slide()
y = judul(s, "Validasi Modul Geometri", "Konversi 68 landmark → 3 sudut Cobb, diuji terhadap 481 sudut ground truth")
gambar(s, "04-validasi-sudut.png", 0.85, y + 0.05, 11.6, 2.75)
tabel(s, 2.6, y + 2.95, 8.1, [
    ["Sudut", "MAE", "Median galat", "Korelasi"],
    ["Utama", "0,151°", "0,002°", "0,9876"],
    ["Atas", "0,078°", "0,002°", "0,9960"],
    ["Bawah", "0,425°", "0,002°", "0,9754"],
    ["Gabungan", "0,218°", "0,002°", "0,9898"],
], [2.4, 1.9, 1.9, 1.9], 11.5, 0.33, sorot={4})
catatan(s, "95,8 % citra cocok dalam 0,01°. Sisa galatnya hampir seluruhnya berasal dari "
           "14 citra bermasalah — bukan dari geometrinya.", H - 0.95, HIJAU)

# =========================================================== 13. TEMUAN 1
s = slide()
y = judul(s, "Temuan 1 — Sudut Ketiga Ditentukan Ambang yang Rapuh",
          "Kode evaluasi resmi memilih rumus lewat satu ambang tajam, tanpa transisi")
gambar(s, "05-ambang-cabang.png", 0.9, y + 0.1, 6.0, 3.3)
tabel(s, 7.2, y + 0.35, 5.2, [
    ["Jarak ke ambang", "Citra", "Lompatan maks"],
    ["< 0,05", "27  (5,6 %)", "33,1°"],
    ["< 0,10", "55  (11,4 %)", "41,8°"],
    ["< 0,20", "162  (33,7 %)", "73,2°"],
], [2.0, 1.6, 1.6], 12, 0.42, sorot={1})
kotak(s, 7.2, y + 2.3, 5.2, 1.3,
      "Untuk 27 citra, pergeseran landmark yang sangat kecil dapat mengubah sudut yang "
      "dilaporkan sampai 33°.\n\nBandingkan: variabilitas antar-pengamat ~5°.", 13, True, MERAH)
catatan(s, "Ini penopang terkuat arah uncertainty: ada citra yang sudutnya memang "
           "ill-conditioned. Model yang jujur seharusnya melaporkannya, bukan menebak satu angka.",
        H - 1.05, HIJAU)

# =========================================================== 14. TEMUAN 2
s = slide()
y = judul(s, "Temuan 2 — Ground Truth Memuat Sudut yang Mustahil",
          "Kode resmi meng-clip kosinus ke [0,1], sehingga arccos tidak pernah melampaui 90°")
tabel(s, 1.5, y + 0.4, 10.3, [
    ["Citra", "GT utama", "GT atas", "GT bawah", "Nilai Kordon"],
    ["sunhl-1th-30-Dec-2016-161 A AP.jpg", "156,39°", "25,49°", "17,15°", "bad"],
    ["sunhl-1th-09-Jan-2017-204 A AP.jpg", "93,80°", "32,17°", "20,12°", "bad"],
    ["sunhl-1th-10-Jan-2017-221 C AP.jpg", "91,06°", "81,01°", "7,33°", "bad"],
], [4.6, 1.5, 1.4, 1.4, 1.4], 12, 0.44)
poin(s, 1.5, y + 2.35, 10.3, [
    ("Nilai-nilai ini tidak mungkin dihasilkan kode evaluasi resmi.", MERAH, True),
    "Berarti angles.csv dibangkitkan oleh varian kode yang berbeda dari yang beredar.",
    "Sudut Cobb di atas 90° juga tidak masuk akal secara anatomis.",
], 14)
catatan(s, "Ketiganya persis tiga citra yang selisih sudutnya tidak terjelaskan oleh ambang "
           "cabang — jadi 14 citra bermasalah terbagi bersih: 11 karena ambang, 3 karena GT.")

# =========================================================== 15. TEMUAN 3
s = slide()
y = judul(s, "Temuan 3 — Format Mengunci 17, Anatomi Tidak Selalu Patuh",
          "Tiga citra punya anotasi terkurasi dengan kurang dari 17 vertebra")
gambar(s, "06-kasus-275E-penomoran.png", 0.9, y + 0.05, 6.6, 4.0)
poin(s, 7.8, y + 0.15, 4.7, [
    ("Ini bukan data rusak.", HIJAU, True),
    "Anotasi asli memaksa 17 vertebra pada setiap citra; Kordon membuang yang tidak sah.",
    "",
    ("Kasus 275 E: diduga pasien punya vertebra tambahan.", BIRU, True),
    "16 kotak teratas identik persis; yang dibuang kotak PALING BAWAH. Seluruh label "
    "dinomori ulang naik satu.",
], 12.5, 0.44)
catatan(s, "Pasiennya tidak salah — formatnya yang tidak mampu menampung kenyataan. Dataset "
           "yang mengunci 68 titik diam-diam mengasumsikan setiap manusia punya jumlah "
           "vertebra yang sama.", H - 0.95, HIJAU)

# =========================================================== 16. GAP PETA
s = slide()
y = judul(s, "Research Gap", "Daftar pustaka terbelah menjadi dua kelompok yang hampir tidak bersinggungan")
tabel(s, 0.85, y + 0.2, 11.6, [
    ["Kelompok", "Jumlah", "Bahas sudut Cobb?", "Bahas ketidakpastian?"],
    ["Metode estimasi sudut Cobb", "21", "Ya", "Hampir tidak"],
    ["Kuantifikasi ketidakpastian", "10", "Tidak", "Ya"],
    ["Variabilitas pengukuran klinis", "4", "Ya", "Ya, secara klinis"],
    ["Dataset, praproses, backbone", "5", "Sebagian", "Tidak"],
], [4.6, 1.6, 2.6, 2.8], 12, 0.42)
poin(s, 0.85, y + 2.4, 11.6, [
    ("Dari 21 paper metode, hanya 1 yang judulnya memuat istilah ketidakpastian — "
     "dan istilahnya \"ensemble\", tampaknya untuk akurasi.", GELAP, False),
    ("Dari 10 paper ketidakpastian, tidak satu pun judulnya menyebut spine, scoliosis, "
     "Cobb, atau vertebra.", GELAP, False),
    ("Paper variabilitas klinis terbit 1990–2007; paper metode 2017–2026. "
     "Praktis tidak ada tumpang tindih generasi.", GELAP, False),
], 13)
catatan(s, "Ini bukti tingkat JUDUL, bukan teks penuh. Menunjukkan penekanan, bukan ketiadaan — "
           "teks penuh belum dibaca.", H - 0.95, MERAH)

# =================================================== 16b. RUJUKAN MUTAKHIR
s = slide()
y = judul(s, "Rujukan Utama Lima Tahun Terakhir",
          "23 dari 40 entri terbit 2021–2026 — seluruhnya artikel jurnal")
tabel(s, 0.7, y + 0.1, 11.95, [
    ["Rujukan", "Jurnal", "Tahun", "Peran"],
    ["zhu2024metaanalysis", "Spine Deformity", "2024", "Tinjauan sistematis + meta-analisis"],
    ["zhang2022mpfnet", "Medical Image Analysis", "2022", "Baseline Q1"],
    ["zou2023vltenet", "IEEE JBHI", "2023", "Landmark + kemiringan vertebra"],
    ["kumar2024critical", "IEEE Access", "2024", "Analisis kritis — mendukung G4"],
    ["jonkers2026landmarkuq", "Medical Image Analysis", "2026", "UQ landmark anatomis"],
    ["wan2025unsxhrnet", "Comput. Biol. Med.", "2025", "Ketidakpastian anatomis"],
    ["gade2024conformal", "Insights into Imaging", "2024", "Conformal pada citra medis"],
], [3.3, 3.3, 1.1, 4.25], 11.5, 0.42, sorot={1})
catatan(s, "Tiga baris terbawah mempersempit G1: UQ dan conformal SUDAH dipakai pada landmark "
           "anatomis dan pencitraan medis — yang belum, penerapannya pada sudut Cobb.",
        H - 1.0, HIJAU)

# =========================================================== 17. ENAM CELAH
s = slide()
y = judul(s, "Enam Celah dan Kontribusi Proyek", "Label menandai derajat bukti — tiga bertumpu pada pengukuran sendiri")
tabel(s, 0.7, y + 0.15, 11.95, [
    ["", "Celah", "Bukti", "Kontribusi proyek"],
    ["G1", "UQ sudah sampai landmark, belum ke Cobb", "metadata", "Rambatkan UQ landmark → sudut"],
    ["G2", "Metrik tak dikaitkan variabilitas ~5°", "metadata", "5° sebagai acuan eksplisit"],
    ["G3", "Label noise tak ditindaklanjuti", "TERUKUR", "Latih 2 versi, laporkan selisih"],
    ["G4", "Angka dibandingkan lintas-split", "TERUKUR", "Sebut split, jangan silang"],
    ["G5", "Definisi sudut ill-conditioned", "TERUKUR", "Metrik citra dekat-ambang"],
    ["G6", "Efisiensi tak diukur di CPU", "perlu baca", "Latensi CPU, bukan GPU"],
], [0.6, 4.5, 1.5, 5.35], 12, 0.45, sorot={3, 4, 5})
catatan(s, "G5 adalah temuan orisinal proyek ini. Jangan mengklaim \"pertama yang melaporkan\" "
           "sebelum penelusuran literatur sistematis dikerjakan.")

# =========================================================== 18. KEBAHARUAN
s = slide()
y = judul(s, "Kebaharuan", "Apa yang membuat proyek ini layak")
persegi(s, 0.9, y + 0.2, 3.6, 2.6, BIRU)
kotak(s, 1.15, y + 0.45, 3.1, 1.0, "Klaim\nutama", 20, True, PUTIH, spasi=1.1)
kotak(s, 1.15, y + 1.5, 3.1, 1.1,
      "Ketidakpastian terkalibrasi untuk estimasi sudut Cobb pada model ringan",
      13, False, RGBColor(0xCF, 0xE2, 0xF3))
persegi(s, 4.75, y + 0.2, 3.6, 2.6, LATAR_ABU)
kotak(s, 5.0, y + 0.45, 3.1, 1.0, "Temuan\npendukung", 20, True, BIRU, spasi=1.1)
kotak(s, 5.0, y + 1.5, 3.1, 1.1,
      "Ambang rapuh, GT mustahil, dua sumber galat yang terpisah — seluruhnya terukur",
      13, False, GELAP)
persegi(s, 8.6, y + 0.2, 3.85, 2.6, RGBColor(0xE8, 0xF2, 0xE9))
kotak(s, 8.85, y + 0.45, 3.35, 1.0, "Nilai\ntambah", 20, True, HIJAU, spasi=1.1)
kotak(s, 8.85, y + 1.5, 3.35, 1.1,
      "Dua versi anotasi atas citra yang sama memungkinkan studi label noise",
      13, False, GELAP)
poin(s, 0.9, y + 3.1, 11.6, [
    ("Kontribusinya tidak bergantung pada mengalahkan siapa pun.", BIRU, True),
], 15)

# =========================================================== 19. STATUS
s = slide()
y = judul(s, "Status dan Rencana", "Per 2026-09-07")
kotak(s, 0.9, y + 0.1, 5.6, 0.4, "Sudah selesai", 15, True, HIJAU)
poin(s, 0.9, y + 0.55, 5.6, [
    "Tiga dataset terunduh, checksum diverifikasi",
    "Modul geometri + 4 uji diri (MAE 0,218°)",
    "Skrip eksplorasi + notebook interaktif",
    "Dokumentasi lengkap + 27 rujukan ber-DOI",
], 12.5, 0.42)
kotak(s, 6.9, y + 0.1, 5.5, 0.4, "Belum dikerjakan", 15, True, KUNING)
poin(s, 6.9, y + 0.55, 5.5, [
    "Loader dan augmentasi",
    "Backbone ringan + kepala landmark",
    "Modul ketidakpastian",
    "Modul evaluasi (ECE, PICP)",
], 12.5, 0.42)
kotak(s, 0.9, y + 2.65, 11.5, 0.4, "Tiga keputusan sebelum split dibekukan", 15, True, MERAH)
tabel(s, 0.9, y + 3.1, 11.5, [
    ["Keputusan", "Pilihan"],
    ["Berapa citra dipakai", "481 penuh  /  478 (buang vertebra <17)  /  428 (layak latih)"],
    ["Perlakuan 3 citra ber-GT > 90°", "Dibuang  /  di-clip ke 90°"],
    ["Anotasi mana", "Asli  /  terkurasi  /  keduanya sebagai perbandingan"],
], [4.2, 7.3], 12, 0.4)

# =========================================================== 20. BATASAN
s = slide()
y = judul(s, "Yang Tidak Boleh Diklaim", "Batas kejujuran proyek ini")
butir = [
    "Bukan validitas klinis atau kesiapan pakai — ini studi retrospektif pada satu dataset publik",
    "Bukan generalisasi ke populasi Indonesia — data dari satu rumah sakit di Kanada, satu sistem pencitraan EOS",
    "Jangan membandingkan angka dengan paper lain tanpa memastikan split-nya identik",
    "Jangan menyebut 609 citra — yang dipakai 481, dan setelah Consistent Split menjadi 431 latih / 50 uji",
    "Jangan memperlakukan sudut ground truth sebagai kebenaran mutlak — tiga citra punya sudut yang mustahil",
]
yy = y + 0.35
for b in butir:
    persegi(s, 1.0, yy, 11.3, 0.78, LATAR_ABU)
    persegi(s, 1.0, yy, 0.055, 0.78, MERAH)
    kotak(s, 1.25, yy + 0.08, 10.9, 0.62, b, 13, False, GELAP, jangkar=MSO_ANCHOR.MIDDLE)
    yy += 0.92

# =========================================================== 21. PENUTUP
s = slide()
persegi(s, 0, 0, W, H, BIRU)
kotak(s, 1.0, 1.7, W - 2.0, 1.0, "Terima kasih", 40, True, PUTIH)
persegi(s, 1.0, 2.95, 2.2, 0.055, RGBColor(0x7F, 0xB3, 0xE0))
kotak(s, 1.0, 3.35, W - 2.0, 0.5, "Seluruh angka dapat direproduksi:", 15, False,
      RGBColor(0xCF, 0xE2, 0xF3))
kotak(s, 1.0, 3.85, W - 2.0, 1.3,
      "bash scripts/download_data.sh\npython src/geometry/cobb.py\npython scripts/explore_data.py",
      16, True, PUTIH, spasi=1.35)
kotak(s, 1.0, H - 1.5, W - 2.0, 0.5, "github.com/Redoqx/Skoliosis-MetPen", 15, True,
      RGBColor(0xAF, 0xC9, 0xE3))

# ------------------------------------------------------------ nomor slide
total = len(prs.slides._sldIdLst)
for i, sl in enumerate(prs.slides, 1):
    if i in (1, total):
        continue
    nomor(sl, i, total)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print("tersimpan :", OUT)
print("slide     :", total)
print("ukuran    : %.1f KB" % (OUT.stat().st_size / 1024))
