"""ADIM 1 · VERİ ÖN İŞLEME: ham katalogdan analize hazır, temiz bir tablo üretir.

Sırasıyla:
  1. Temizleme:      eksik değer, tekrar eden kayıt, alan dışı ve hatalı derinlik silinir
  2. İndirgeme:      Mc (tamamlanmışlık büyüklüğü) altındaki küçük depremler çıkarılır
  3. Dönüştürme:     sürekli değerler sınıflara ayrılır (derinlik, büyüklük), yeni öznitelikler türetilir
                     (mevsim, gün dilimi, dönem...). Birliktelik kuralları bu sınıflarla çalışır.

Her adımda kaç kaydın silindiği kaydedilir; "Veri ve Ön İşleme" sayfasındaki tablo buradan gelir.
"""
import numpy as np
import pandas as pd

from . import ayarlar as C
from .cografya import haversine_km

# ---------------------------------------------------------------- Sınıflar (ayrıklaştırma)
# Kurumlar büyüklüğü farklı ölçeklerle verir (ML, Mw, mb...). Benzer türler tek grupta toplanır.
MAG_GROUPS = {
    "md": "Md (süre)", "ml": "ML (yerel)", "mlh": "ML (yerel)", "mlv": "ML (yerel)",
    "mb": "mb (cisim dalgası)", "mpv": "mb (cisim dalgası)", "mpva": "mb (cisim dalgası)", "mpsp": "mb (cisim dalgası)",
    "ms": "Ms (yüzey dalgası)", "msz": "Ms (yüzey dalgası)",
    "mw": "Mw (moment)", "mww": "Mw (moment)", "mwr": "Mw (moment)", "mwc": "Mw (moment)", "mwb": "Mw (moment)",
}

DEPTH_BINS = [0, 10, 20, 40, np.inf]
DEPTH_LABELS = ["Çok sığ (0-10 km)", "Sığ (10-20 km)", "Orta (20-40 km)", "Derin (>40 km)"]
# GİZLİ EKSİK DEĞER: kurumlar derinliği hesaplayamayınca 0, 5, 10 veya 33 km yazar. Bunlar gerçek ölçüm
# olmadığı için ayrı bir "Belirsiz" sınıfına konur.
FIXED_DEPTHS = [0.0, 5.0, 10.0, 33.0]
FIXED_DEPTH_LABEL = "Belirsiz (sabit derinlik)"
MAG_BINS = [0, 4.0, 5.0, 6.0, 10]
MAG_LABELS = ["M<4", "M4-4.9", "M5-5.9", "M6+"]
SEASONS = {12: "Kış", 1: "Kış", 2: "Kış", 3: "İlkbahar", 4: "İlkbahar", 5: "İlkbahar",
           6: "Yaz", 7: "Yaz", 8: "Yaz", 9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar"}


# ---------------------------------------------------------------- Yardımcılar
def magnitude_of_completeness(mags: np.ndarray, bin_width: float = 0.1, correction: float = 0.2) -> float:
    """Mc: deprem ağının hiçbir depremi kaçırmadan kaydedebildiği en küçük büyüklük.

    Yöntem (maksimum eğrilik): büyüklük histogramında en çok depremin olduğu değer bulunur, üstüne 0,2 eklenir.
    Neden? Küçük depremlerin bir kısmı cihazlarca kaçırılır; histogramın tepesinden küçük taraf eksiktir.
    """
    mags = np.round(np.asarray(mags) / bin_width) * bin_width
    vals, counts = np.unique(np.round(mags, 1), return_counts=True)
    return float(np.round(vals[np.argmax(counts)] + correction, 1))   # ★ en sık değer + 0,2


def epoch_seconds(times: pd.Series) -> np.ndarray:
    """Zaman damgalarını 1970'ten beri geçen saniyeye çevirir (zaman farkı hesaplamak kolaylaşır)."""
    return (times - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def _flag_duplicates(df: pd.DataFrame) -> np.ndarray:
    """Yakın tekrarları bulur: aynı depremin farklı kurumlardan gelen ikinci kaydı.

    Tablo zamana göre sıralı olduğu için her kaydı yalnızca sonraki 3 kayıtla karşılaştırmak yeter.
    Zaman, mesafe ve büyüklük farkı aynı anda küçükse ikinci kayıt tekrar olarak işaretlenir.
    """
    t = epoch_seconds(df["time_utc"])
    lat, lon, mag = df["latitude"].to_numpy(), df["longitude"].to_numpy(), df["magnitude"].to_numpy()
    dup = np.zeros(len(df), dtype=bool)
    for k in range(1, 4):                          # 1., 2. ve 3. sonraki kayıtla karşılaştır
        dt = t[k:] - t[:-k]                                   # zaman farkı (sn)
        dd = haversine_km(lat[:-k], lon[:-k], lat[k:], lon[k:])  # mesafe (km)
        dm = np.abs(mag[k:] - mag[:-k])                       # büyüklük farkı
        hit = (dt <= C.DUP_TIME_SEC) & (dd <= C.DUP_DIST_KM) & (dm <= C.DUP_MAG_DIFF)   # ★ üçü birden
        dup[k:] |= hit
    return dup


# ---------------------------------------------------------------- Ana fonksiyon
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Ham katalogu temizler ve öznitelik ekler.

    Döndürdükleri:
      df      temiz katalog (analizlerin hepsi bunu kullanır)
      report  her adımda kaç kayıt silindiği, Mc değeri vb.
      pre_mc  Mc filtresinden önceki büyüklükler (büyüklük histogramını çizmek için)
    """
    steps = []

    def log(name, desc, before, after):
        """Bir temizleme adımını rapora yazar."""
        steps.append({"adım": name, "açıklama": desc, "önce": before, "sonra": after, "silinen": before - after})

    # ---- 1) TEMİZLEME --------------------------------------------------------
    n0 = len(df)
    df = df.dropna(subset=["time_utc", "latitude", "longitude", "magnitude"]).copy()
    log("Eksik değer", "Zaman, koordinat veya büyüklüğü boş olan kayıtlar silindi", n0, len(df))

    n = len(df)
    df = df.drop_duplicates(subset=["source_event_id"])
    log("Aynı kimlik", "Aynı olay kimliğiyle iki kez gelen kayıtlar silindi", n, len(df))

    n = len(df)
    in_box = df["latitude"].between(C.LAT_MIN, C.LAT_MAX) & df["longitude"].between(C.LON_MIN, C.LON_MAX)
    df = df[in_box]
    log("Bölge filtresi", f"Enlem {C.LAT_MIN}-{C.LAT_MAX}°, boylam {C.LON_MIN}-{C.LON_MAX}° dışı silindi", n, len(df))

    n = len(df)
    df["depth_km"] = df["depth_km"].clip(lower=0)            # negatif derinlik (kayıt hatası) → 0
    df = df[df["depth_km"] <= C.MAX_DEPTH_KM]
    log("Derinlik", f"{C.MAX_DEPTH_KM:.0f} km'den derin (bölge için fiziksel olarak şüpheli) kayıtlar silindi", n, len(df))

    n = len(df)
    df = df.sort_values("time_utc").reset_index(drop=True)
    df = df[~_flag_duplicates(df)].reset_index(drop=True)
    log("Yakın tekrar", f"{C.DUP_TIME_SEC:.0f} sn, {C.DUP_DIST_KM:.0f} km ve {C.DUP_MAG_DIFF} büyüklük içinde "
        "tekrar eden kayıtlar (farklı kurumların aynı olayı) silindi", n, len(df))

    # Büyüklük türlerini grupla, sabitlenmiş (gerçek olmayan) derinlikleri işaretle
    df["mag_type"] = df["mag_type"].astype(str).str.lower().str.strip()
    df["mag_group"] = df["mag_type"].map(MAG_GROUPS).fillna("Diğer / belirsiz")
    df["fixed_depth"] = df["depth_km"].isin(FIXED_DEPTHS)

    # ---- 2) İNDİRGEME: Mc altındaki depremleri çıkar ---------------------------
    mc = magnitude_of_completeness(df["magnitude"].to_numpy())
    n = len(df)
    # Histogram için filtreden önceki büyüklükler saklanır
    pre_mc = pd.DataFrame({"magnitude": df["magnitude"].to_numpy(),
                           "yil": df["time_utc"].dt.tz_convert("Europe/Istanbul").dt.year.to_numpy(),
                           "mag_group": df["mag_group"].to_numpy()})
    df = df[df["magnitude"] >= mc - 1e-9].reset_index(drop=True)   # ★ yalnızca Mc ve üstü kalır
    log("Tamamlanmışlık (Mc)", f"Mc = {mc:.1f}; altındaki depremler analizden çıkarıldı", n, len(df))

    # ---- 3) DÖNÜŞTÜRME: yeni öznitelikler ve sınıflar ---------------------------
    local = df["time_utc"].dt.tz_convert("Europe/Istanbul")      # Türkiye saati
    df["yil"] = local.dt.year
    df["ay"] = local.dt.month
    df["saat"] = local.dt.hour
    df["mevsim"] = df["ay"].map(SEASONS)
    # pd.cut: sürekli bir değeri aralıklara bölüp her aralığa bir etiket verir (ayrıklaştırma)
    df["gun_dilimi"] = pd.cut(df["saat"], [-1, 5, 11, 17, 23], labels=["Gece (00-06)", "Sabah (06-12)",
                                                                       "Öğleden sonra (12-18)", "Akşam (18-24)"]).astype(str)
    df["donem"] = pd.cut(df["yil"], [1989, 1999, 2009, 2019, 2100],
                         labels=["1990-1999", "2000-2009", "2010-2019", "2020+"]).astype(str)
    df["derinlik_sinifi"] = pd.cut(df["depth_km"], DEPTH_BINS, labels=DEPTH_LABELS, right=False).astype(str)
    df.loc[df["fixed_depth"], "derinlik_sinifi"] = FIXED_DEPTH_LABEL
    df["buyukluk_sinifi"] = pd.cut(df["magnitude"], MAG_BINS, labels=MAG_LABELS, right=False).astype(str)
    df["onceki_olaydan_saat"] = df["time_utc"].diff().dt.total_seconds() / 3600

    report = {
        "steps": steps,
        "mc": mc,
        "n_raw": n0,
        "n_clean": len(df),
        "fixed_depth_ratio": float(df["fixed_depth"].mean()),
    }
    return df, report, pre_mc
