from io import BytesIO
from pathlib import Path
import shutil
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import ExifTags, Image

try:
    import rawpy
except ImportError:
    rawpy = None

FOLDER_INPUT = Path("sample_photos")
FOLDER_OUTPUT = Path("output_v1.2")
EKSTENSI_DIDUKUNG = {".jpg", ".jpeg", ".nef"}

UKURAN_GRID = 6
TARGET_LEBAR = 1000

BATAS_GELAP = 45
BATAS_TAJAM = 35
BATAS_CLIP_GELAP = 25.0    
BATAS_CLIP_TERANG = 5.0    
MODE_SORTIR = "tanggal"

def konversi_float(nilai, digit=None):
    if nilai is None:
        return None
    try:
        hasil = float(nilai)
        return round(hasil, digit) if digit is not None else hasil
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def ekstrak_metadata_dari_pil(img):
    exif = img.getexif()
    model = exif.get(272)

    exif_detail = exif.get_ifd(ExifTags.IFD.Exif)
    iso = exif_detail.get(34855)
    if isinstance(iso, (tuple, list)):
        iso = iso[0] if iso else None

    return{
        "kamera" : model.strip() if isinstance(model, str) else model,
        "tanggal_foto" : exif_detail.get(36867),
        "iso" : iso,
        "focal_mm": konversi_float(exif_detail.get(37386), digit=1),
        "shutter_s": konversi_float(exif_detail.get(33434), digit=5),
        "aperture": konversi_float(exif_detail.get(33437), digit=1)
    }


def baca_exif(path_foto):
    info_dasar = {
        "nama_file" : path_foto.name,
        "ekstensi" : path_foto.suffix.lower(),
        "kamera" : None,
        "tanggal_foto": None,
        "iso": None,
        "focal_mm": None,
        "shutter_s": None,
        "aperture": None,
        "path_asal": str(path_foto),
    } 

    try:
        with Image.open(path_foto) as img:
            info_dasar.update(ekstrak_metadata_dari_pil(img))
    except Exception:
        pass


    if info_dasar["ekstensi"] == ".nef" and info_dasar["tanggal_foto"] is None and rawpy is not None:
        try:
            with rawpy.imread(str(path_foto)) as raw:
                thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(BytesIO(thumb.data)) as img_thumb:
                    info_dasar.update(ekstrak_metadata_dari_pil(img_thumb))
        except Exception:
            pass
    return info_dasar


def baca_gamber_cv(path_foto):
    ext = path_foto.suffix.lower()

    if ext in {".jpg", ".jpeg"}:
        return cv2.imread(str(path_foto))

    if ext == ".nef":
        if rawpy is None:
            return None
        try:
            with rawpy.imread(str(path_foto)) as raw:
                thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                buffer = np.frombuffer(thumb.data, dtype=np.uint8)
                return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if thumb.format == rawpy.ThumbFormat.BITMAP:
                return cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return None

def analisis_visual(path_foto, iso = None,  ukuran_grid=UKURAN_GRID, target_lebar=TARGET_LEBAR):
    img = baca_gamber_cv(path_foto)
    if img is None:
        return None, None, None, None, None, None

    h, w = img.shape[:2]
    if w > target_lebar:
        skala = target_lebar / w
        img = cv2.resize(img, (target_lebar, int(h * skala)))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kecerahan = round(float(gray.mean()), 2)
    kontras = round(float(gray.std()), 2)
    shadow_clip = round(float((gray <= 5).mean() * 100), 2)
    highlight_clip = round(float((gray >= 250).mean() * 100), 2)

    ksize = (5,5) if (isinstance(iso, (int, float)) and iso >= 1600) else (3, 3)
    gray_halus = cv2.GaussianBlur(gray, ksize, 0)

    gh, gw = gray_halus.shape
    step_h, step_w = gh // ukuran_grid, gw // ukuran_grid
    if step_h == 0 or step_w == 0:
        skor_lap = cv2.Laplacian(gray_halus, cv2.CV_64F).var()
        gx = cv2.Sobel(gray_halus, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_halus, cv2.CV_64F, 0, 1, ksize=3)
        skor_sobel = (gx**2 + gy**2).mean()
        return round(float(skor_lap), 2), round(float(skor_sobel), 2), kecerahan, kontras, shadow_clip, highlight_clip

    skor_lap_kotak = []
    skor_sobel_kotak = []
    for i in range(ukuran_grid):
        for j in range(ukuran_grid):
            kotak = gray_halus[i * step_h:(i + 1) * step_h, j * step_w:(j + 1) * step_w]
            if kotak.size > 0:
                skor_lap_kotak.append(cv2.Laplacian(kotak, cv2.CV_64F).var())
                gx = cv2.Sobel(kotak, cv2.CV_64F, 1, 0, ksize=3)
                gy = cv2.Sobel(kotak, cv2.CV_64F, 0, 1, ksize=3)
                skor_sobel_kotak.append((gx**2 + gy**2).mean())

    lap_top3 = float(np.mean(sorted(skor_lap_kotak, reverse=True)[:3]))
    sobel_top3 = float(np.mean(sorted(skor_sobel_kotak, reverse=True)[:3]))
    return round(lap_top3, 2), round(sobel_top3, 2), kecerahan, kontras, shadow_clip, highlight_clip

def tentukan_label(baris):
    skor = baris["skor_tajam"]
    kecerahan = baris["kecerahan"]
    shutter = baris["shutter_s"]
    focal = baris["focal_mm"]
    aperture = baris["aperture"]
    highlight_clip = baris["highlight_clip_pct"]
    shadow_clip = baris["shadow_clip_pct"]

    if skor is None:
        return "GAGAL_BACA"

    if shutter is not None and shutter >= 1.:
        return "LONG_EXPOSURE"

    if shutter is not None and focal is not None and focal > 0:
        if shutter > (1.0 / focal):
            return "RISIKO_SHAKE"
        
    if highlight_clip is not None and highlight_clip >= BATAS_CLIP_TERANG:
        return "CEK_OVEREXPOSED"

    if (kecerahan is not None and kecerahan < BATAS_GELAP) or (
        shadow_clip is not None and shadow_clip >= BATAS_CLIP_GELAP
    ):
        return "CEK_GELAP"

    if skor < BATAS_TAJAM:
        return "CEK_BLUR"
    
    return "AMAN"


def ekstrak_bulan(tanggal_foto):
    if isinstance(tanggal_foto, str) and len(tanggal_foto) >= 7 and tanggal_foto[4] == ":":
        return tanggal_foto[:7].replace(":", "-")
    return "tanpa_tanggal"


def ekstrak_lensa(focal_mm, aperture):
    if pd.isna(focal_mm) and pd.isna(aperture):
        return "lensa_tidak_diketahui"
    focal_str = f"{int(round(focal_mm))}mm" if pd.notna(focal_mm) else "xxmm"
    ap_str = f"f{aperture:.1f}" if pd.notna(aperture) else "fxx"
    return f"{focal_str}_{ap_str}"


def salin_terorganisir(df, folder_tujuan, mode=MODE_SORTIR):
    for _, baris in df.iterrows():
        if mode == "lensa":
            grup = ekstrak_lensa(baris["focal_mm"], baris["aperture"])
        else:
            grup = ekstrak_bulan(baris["tanggal_foto"])
        folder_target = folder_tujuan / grup / baris["label"]
        folder_target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(baris["path_asal"], folder_target / baris["nama_file"])


def buat_grafik_ringkasan(df, path_simpan):
    df_valid = df.dropna(subset=["skor_tajam", "kecerahan"]).copy()
    if df_valid.empty:
        return

    warna_label = {
        "AMAN": "#2ecc71",
        "LONG_EXPOSURE": "#3498db",
        "RISIKO_SHAKE": "#e67e22",
        "CEK_GELAP": "#8e44ad",
        "CEK_BLUR": "#e74c3c",
        "GAGAL_BACA": "#7f8c8d",
        "CEK_OVEREXPOSED": "#f1c40f",
    }
        
    df_urut = df_valid.sort_values("skor_tajam")
    tinggi = max(5, len(df_urut) * 0.42)

    fig, axes = plt.subplots(1, 2, figsize=(13, tinggi))

    warna_batang = [warna_label.get(lbl, "#7f8c8d") for lbl in df_urut["label"]]
    axes[0].barh(df_urut["nama_file"], df_urut["skor_tajam"], color=warna_batang)
    axes[0].set_title(f"Skor Ketajaman (Grid {UKURAN_GRID}x{UKURAN_GRID} + ISO-Adaptive Blur)")
    axes[0].set_xlabel("Skor Laplacian (Rata-Rata Top-3)")
    axes[0].grid(axis="x", alpha=0.3)

    for lbl, grup in df_valid.groupby("label"):
        axes[1].scatter(
            grup["kecerahan"],
            grup["skor_tajam"],
            label=lbl,
            color=warna_label.get(lbl,"#7f8c8d"),
            s=90,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
        )
    axes[1].axvline(BATAS_GELAP, color="#8e44ad", linestyle="--", alpha=0.6, label=f"Batas Gelap ({BATAS_GELAP})")
    axes[1].set_title("Kecerahan Rata-Rata vs. Skor Ketajaman")
    axes[1].set_xlabel("Kecerahan (0 = Gelap, 255 = Terang)")
    axes[1].set_ylabel("Skor Ketajaman")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path_simpan, dpi=150)
    plt.close(fig)


def main():
    if not FOLDER_INPUT.exists():
        print(f"Folder '{FOLDER_INPUT} tidak ditemukan. Pastikan menjalankan skrip dari folder belajar-ai.")
        return

    daftar_file = sorted(
        p for p in FOLDER_INPUT.iterdir()
        if p.is_file() and p.suffix.lower() in EKSTENSI_DIDUKUNG
    )
    if not daftar_file:
        print(f"Tidak ada file JPEG/NEF di '{FOLDER_INPUT}'.")
        return

    if any(p.suffix.lower() == ".nef" for p in daftar_file) and rawpy is None:
        print("Peringatan: rawpy belum terpasang, file .NEF akan diberi label GAGAL_BACA.")

    mulai = time.perf_counter()
    hasil = []

    for path_foto in daftar_file:
        baris = baca_exif(path_foto)
        skor, skor_sobel, kecerahan, kontras, shadow_clip, highlight_clip = analisis_visual(path_foto, iso=baris["iso"])
        baris["skor_tajam"] = skor
        baris["skor_sobel"] = skor_sobel
        baris["kecerahan"] =  kecerahan
        baris["kontras"] = kontras
        baris["shadow_clip_pct"] = shadow_clip
        baris["highlight_clip_pct"] = highlight_clip
        baris["label"] = tentukan_label(baris)
        hasil.append(baris)

    df = pd.DataFrame(hasil)

    FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)
    salin_terorganisir(df, FOLDER_OUTPUT / "terorganisir")

    kolom_csv = [
        "nama_file", "ekstensi", "kamera", "tanggal_foto",
    "iso", "focal_mm", "shutter_s", "aperture",
    "kecerahan", "kontras", "shadow_clip_pct", "highlight_clip_pct",
    "skor_tajam", "skor_sobel", "label",
    ]

    df[kolom_csv].sort_values("skor_tajam", na_position="last").to_csv(
        FOLDER_OUTPUT / "laporan_foto.csv", index=False
    )

    buat_grafik_ringkasan(df, FOLDER_OUTPUT / "ringkasan_foto.png")
    durasi = time.perf_counter() - mulai

    print(f"=== SELESAI dalam {durasi:.2f} detik ===")
    print(f"Total file diproses: {len(df)} ({df['ekstensi'].value_counts().to_dict()})")
    print("\nDistribusi label:")
    print(df["label"].value_counts().to_string())
    print("\nTabel ringkasan:")
    kolom_tampil = [
        "nama_file", "iso", "aperture", "kecerahan",
    "shadow_clip_pct", "highlight_clip_pct",
    "skor_tajam", "label",
    ]
    print(df[kolom_tampil].sort_values("skor_tajam", na_position="last").to_string(index=False))
    print(f"\nHasil tersimpan di: {FOLDER_OUTPUT.resolve()}")

if __name__ == "__main__":
    main()