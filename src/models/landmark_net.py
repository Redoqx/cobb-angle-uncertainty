"""Jaringan landmark ringan: MobileNetV3-Small + kepala regresi koordinat.

Keputusan yang diwujudkan (docs/status-dan-rencana.md Bagian 4.2):
  K6  MobileNetV3-Small, masukan 1024 x 384
  K7  regresi koordinat langsung, bukan heatmap

Kepala jaringan mengeluarkan 136 nilai, yaitu x dan y seluruh 68 landmark,
dalam koordinat KANVAS yang dinormalisasi ke [0,1]. Normalisasi ini hanya
mempermudah optimasi; pemanggil mengalikannya kembali dengan ukuran kanvas lalu
memetakannya ke piksel asli sebelum menghitung sudut.

Dengan `heteroskedastik=True` kepala mengeluarkan 272 nilai: 136 rerata dan 136
log-varians, sesuai Persamaan NLL Gaussian pada Section II. Itu dipakai mulai
T4; model dasar T3 memakai `False`.

Catatan praproses: citra proyek ini keabuan satu kanal, sedangkan bobot
ImageNet menuntut tiga kanal. Kanal tunggal digandakan menjadi tiga agar bobot
pra-latih tetap dapat dipakai. Dengan hanya 331 citra latih, pra-pelatihan
ImageNet bukan kemewahan melainkan penopang utama terhadap overfitting.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tvm

from src.geometry.cobb import N_POINTS

# Rerata dan simpangan baku ImageNet, dipakai hanya bila bobot pra-latih aktif.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class JaringanLandmark(nn.Module):
    """MobileNetV3-Small dengan kepala regresi koordinat yang ringkas.

    Parameter
    ---------
    heteroskedastik : bool
        False  -> keluaran (B, 68, 2) rerata saja                 (T3)
        True   -> tambahan (B, 68, 2) log-varians                 (T4)
    pralatih : bool
        Memakai bobot ImageNet. Sangat dianjurkan pada 331 citra.
    kanal_antara, petak : ukuran kepala; nilai bawaan dipilih agar jumlah
        parameter model tetap di kisaran pembanding efisiensi 1,7 juta.
    dropout : peluang dropout sebelum lapis keluaran. Bawaan 0 (mati). Hanya
        dipakai pembanding MC dropout pada T8; metode utama tidak memakainya.
    backbone : 'mobilenet_v3_small' | 'resnet50'
        Bawaannya MobileNetV3-Small, yaitu metode utama; JANGAN diubah untuk
        hasil utama. Pilihan `resnet50` ada sebagai JANGKAR AKURASI (temuan B7
        tinjauan 1 Nov 2026): tanpa satu pun pembanding berkapasitas besar yang
        dilatih pada pembagian yang sama, pembaca tidak dapat menilai apakah
        MAE 6,5 derajat adalah akibat sengaja tidak mengejar akurasi atau
        sekadar model yang kurang matang. Resepnya sengaja identik -- hanya
        backbone-nya yang berganti -- sehingga selisihnya dapat dibebankan
        pada kapasitas.
    """

    KANAL = {"mobilenet_v3_small": 576, "resnet50": 2048}

    def __init__(self, heteroskedastik: bool = False, pralatih: bool = True,
                 kanal_antara: int = 128, petak: tuple[int, int] = (8, 3),
                 dropout: float = 0.0,
                 backbone: str = "mobilenet_v3_small",
                 kepala: str = "global", naik: int = 4):
        super().__init__()
        if backbone not in self.KANAL:
            raise ValueError("backbone tidak dikenal: %s" % backbone)
        if kepala not in ("global", "heatmap"):
            raise ValueError("kepala tidak dikenal: %s" % kepala)
        self.heteroskedastik = heteroskedastik
        self.pralatih = pralatih
        self.dropout = float(dropout)
        self.nama_backbone = backbone
        self.nama_kepala = kepala
        self.naik = int(naik)

        if backbone == "mobilenet_v3_small":
            bobot = (tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1
                     if pralatih else None)
            self.backbone = tvm.mobilenet_v3_small(weights=bobot).features
        else:
            bobot = tvm.ResNet50_Weights.IMAGENET1K_V2 if pralatih else None
            r = tvm.resnet50(weights=bobot)
            # avgpool dan fc dibuang: lehernya sendiri yang memampatkan, sama
            # seperti pada jalur MobileNet, supaya kepalanya tetap identik.
            self.backbone = nn.Sequential(
                r.conv1, r.bn1, r.relu, r.maxpool,
                r.layer1, r.layer2, r.layer3, r.layer4)

        # Peta fitur untuk masukan 1024 x 384 berukuran 576 x 32 x 12.
        # Kepala memampatkannya dua kali: lebar kanal dulu lewat konvolusi 1x1,
        # lalu luas spasial lewat pooling adaptif. Tanpa pemampatan itu, satu
        # lapis penuh dari 576*32*12 akan menelan puluhan juta parameter dan
        # klaim ringan langsung runtuh.
        lapis_leher = [
            nn.Conv2d(self.KANAL[backbone], kanal_antara, kernel_size=1,
                      bias=False),
            nn.BatchNorm2d(kanal_antara),
            nn.Hardswish(inplace=True),
        ]
        # Pooling adaptif HANYA untuk kepala global. Kepala heatmap justru
        # memerlukan luas spasialnya tetap utuh, jadi lehernya berhenti di
        # pemampatan kanal saja.
        if kepala == "global":
            lapis_leher.append(nn.AdaptiveAvgPool2d(petak))
        self.leher = nn.Sequential(*lapis_leher)

        if kepala == "heatmap":
            # KEPALA HEATMAP (temuan A6). Kepala global memampatkan peta fitur
            # ke petak 8 x 3, sehingga satu petak menutupi 291 piksel asli,
            # yaitu 3,3 kali tinggi satu vertebra (88,7 px median). Jaringan
            # diminta melokalisasi anatomi dari representasi yang satuan
            # spasial terhalusnya lebih kasar daripada anatominya sendiri.
            #
            # Kepala ini tidak memampatkan. Ia menaikkan peta fitur backbone
            # (stride 32) sebanyak `naik` kali lipat lewat interpolasi bilinear
            # plus konvolusi, menghasilkan 68 peta panas, lalu mengambil
            # koordinatnya dengan soft-argmax. Pada naik=4 strideiya menjadi 8
            # piksel kanvas, yaitu sekitar 1/5 tinggi vertebra.
            #
            # Ketidakpastiannya BUKAN keluaran terpisah: ia SEBARAN peta
            # panasnya sendiri. Varians softmax atas sumbu x dan y langsung
            # menjadi sigma per koordinat, sehingga rerata dan varians berasal
            # dari satu besaran yang sama dan tidak dapat saling bertentangan.
            # Ini juga menghapus jepitan log-varians beserta persoalan A5.
            self.hm = nn.Sequential(
                nn.Conv2d(kanal_antara, kanal_antara, 3, padding=1, bias=False),
                nn.BatchNorm2d(kanal_antara),
                nn.Hardswish(inplace=True),
                nn.Conv2d(kanal_antara, N_POINTS, 1),
            )
            self.buang = (nn.Dropout2d(self.dropout) if self.dropout > 0
                          else nn.Identity())
            # Suhu softmax dipelajari: ia menentukan seberapa tajam peta panas
            # dibaca, dan karena itu menentukan skala sigma. Dibiarkan tetap,
            # sigma akan terkunci pada lebar yang kebetulan dipilih di awal.
            self.log_suhu = nn.Parameter(torch.zeros(1))
            return

        n_masuk = kanal_antara * petak[0] * petak[1]
        n_keluar = 2 * N_POINTS * (2 if heteroskedastik else 1)
        # Dropout dipakai HANYA oleh pembanding MC dropout pada T8. Letaknya
        # sesudah pooling dan sebelum lapis keluaran, yaitu satu-satunya tempat
        # di jaringan ini yang berisi fitur padat. Memasangnya di dalam
        # backbone konvolusi akan merusak bobot pra-latih dan mengubah lebih
        # dari satu hal sekaligus, sehingga pembandingnya tidak lagi bersih.
        self.buang = nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity()
        self.kepala = nn.Linear(n_masuk, n_keluar)

        # Mulai dari tengah kanvas: koordinat ternormalisasi 0,5. Tanpa ini
        # langkah-langkah awal pelatihan terbuang hanya untuk menggeser seluruh
        # prediksi dari nol ke wilayah citra.
        nn.init.zeros_(self.kepala.weight)
        with torch.no_grad():
            bias = torch.zeros(n_keluar)
            bias[:2 * N_POINTS] = 0.5
            if heteroskedastik:
                # log-varians awal 0 berarti varians 1 piksel-ternormalisasi;
                # terlalu besar. -4 setara simpangan baku sekitar 0,135.
                bias[2 * N_POINTS:] = -4.0
            self.kepala.bias.copy_(bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: (B, 1, 1024, 384) rentang [0,1]."""
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        if self.pralatih:
            rerata = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            simpangan = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            x = (x - rerata) / simpangan

        f = self.leher(self.backbone(x))

        if self.nama_kepala == "heatmap":
            return self._maju_heatmap(f)

        y = self.kepala(self.buang(torch.flatten(f, 1)))

        b = y.shape[0]
        if not self.heteroskedastik:
            return {"titik": y.view(b, N_POINTS, 2)}
        rerata, log_var = y[:, :2 * N_POINTS], y[:, 2 * N_POINTS:]
        return {"titik": rerata.view(b, N_POINTS, 2),
                "log_var": log_var.view(b, N_POINTS, 2)}

    def _maju_heatmap(self, f: torch.Tensor) -> dict[str, torch.Tensor]:
        """Soft-argmax atas 68 peta panas; sigma dari sebaran peta itu sendiri.

        Koordinat yang dikembalikan TERNORMALISASI [0,1] terhadap kanvas, sama
        seperti kepala global, sehingga seluruh alur hilir -- `SKALA`,
        perambatan, conformal -- tidak perlu diubah sama sekali.
        """
        if self.naik > 1:
            f = nn.functional.interpolate(f, scale_factor=self.naik,
                                          mode="bilinear", align_corners=False)
        h = self.hm(self.buang(f))                      # (B, 68, H, W)
        b, k, H, W = h.shape

        # Softmax atas seluruh bidang, bukan per sumbu: peta panas satu
        # landmark adalah SATU sebaran dua dimensi, dan memisahkannya per
        # sumbu akan mengandaikan kebebasan yang justru ingin diukur.
        p = torch.softmax((h * torch.exp(self.log_suhu)).flatten(2), dim=-1)
        p = p.view(b, k, H, W)

        # Pusat piksel, ternormalisasi: (i + 0,5)/H. Memakai i/(H-1) akan
        # menggeser seluruh prediksi setengah piksel dan menggerus akurasi
        # yang justru sedang diperbaiki.
        gy = ((torch.arange(H, device=h.device, dtype=p.dtype) + 0.5) / H)
        gx = ((torch.arange(W, device=h.device, dtype=p.dtype) + 0.5) / W)

        py, px = p.sum(dim=3), p.sum(dim=2)             # sebaran marginal
        my = (py * gy).sum(-1)
        mx = (px * gx).sum(-1)
        # Varians marginal, dijaga tak negatif terhadap galat pembulatan.
        vy = (py * gy.pow(2)).sum(-1) - my.pow(2)
        vx = (px * gx.pow(2)).sum(-1) - mx.pow(2)
        eps = 1e-12
        titik = torch.stack([mx, my], dim=-1)           # (B, 68, 2)
        if not self.heteroskedastik:
            return {"titik": titik, "peta": h}
        log_var = torch.log(torch.stack([vx, vy], dim=-1).clamp_min(eps))
        return {"titik": titik, "log_var": log_var, "peta": h}


def jumlah_parameter(model: nn.Module) -> dict[str, int]:
    def n(m):
        return sum(p.numel() for p in m.parameters())
    kep = getattr(model, "kepala", None) or getattr(model, "hm")
    return {"backbone": n(model.backbone), "leher": n(model.leher),
            "kepala": n(kep), "total": n(model)}
