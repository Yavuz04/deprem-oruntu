"""Veri ön işleme: temizleme, büyüklük türlerini gruplama, Mc analizi, öznitelik türetme."""
import numpy as np
import pandas as pd

from . import config as C
from .geo import haversine_km

MAG_GROUPS = {
    "md": "Md (süre)", "ml": "ML (yerel)", "mlh": "ML (yerel)", "mlv": "ML (yerel)",
    "mb": "mb (cisim dalgası)", "mpv": "mb (cisim dalgası)", "mpva": "mb (cisim dalgası)", "mpsp": "mb (cisim dalgası)",
    "ms": "Ms (yüzey dalgası)", "msz": "Ms (yüzey dalgası)",
    "mw": "Mw (moment)", "mww": "Mw (moment)", "mwr": "Mw (moment)", "mwc": "Mw (moment)", "mwb": "Mw (moment)",
}

DEPTH_BINS = [0, 10, 20, 40, np.inf]
DEPTH_LABELS = ["Çok sığ (0-10 km)", "Sığ (10-20 km)", "Orta (20-40 km)", "Derin (>40 km)"]
# Kurumların derinliği çözemeyince atadığı 0/5/10/33 km gerçek ölçüm değil; bunlar ayrı sınıfta tutulur
FIXED_DEPTHS = [0.0, 5.0, 10.0, 33.0]
FIXED_DEPTH_LABEL = "Belirsiz (sabit derinlik)"
MAG_BINS = [0, 4.0, 5.0, 6.0, 10]
MAG_LABELS = ["M<4", "M4-4.9", "M5-5.9", "M6+"]
SEASONS = {12: "Kış", 1: "Kış", 2: "Kış", 3: "İlkbahar", 4: "İlkbahar", 5: "İlkbahar",
           6: "Yaz", 7: "Yaz", 8: "Yaz", 9: "Sonbahar", 10: "Sonbahar", 11: "Sonbahar"}


def load_raw() -> tuple[pd.DataFrame, str]:
    """Çevrimdışı mod: AFAD arşivi varsa onu, yoksa projeyle gelen birleşik kataloğu okur."""
    from . import afad
    if afad.archive_exists():
        return afad.load_catalog()
    return pd.read_parquet(C.DEFAULT_RAW), "USGS + EMSC + ISC birleşik Türkiye kataloğu"


def magnitude_of_completeness(mags: np.ndarray, bin_width: float = 0.1, correction: float = 0.2) -> float:
    """Maksimum eğrilik (MAXC) yöntemi: en çok olay içeren büyüklük kutusu + düzeltme.

    Analizlerde Mc ve üstü kullanılır.
    """
    mags = np.round(np.asarray(mags) / bin_width) * bin_width
    vals, counts = np.unique(np.round(mags, 1), return_counts=True)
    return float(np.round(vals[np.argmax(counts)] + correction, 1))


def b_value(mags: np.ndarray, mc: float, bin_width: float = 0.1) -> tuple[float, float]:
    """Aki-Utsu en çok olabilirlik b-değeri ve Shi-Bolt standart hatası."""
    m = np.asarray(mags)
    m = m[m >= mc - 1e-9]
    n = len(m)
    if n < 30:
        return np.nan, np.nan
    b = np.log10(np.e) / (m.mean() - (mc - bin_width / 2))
    se = 2.3 * b**2 * np.sqrt(((m - m.mean()) ** 2).sum() / (n * (n - 1)))
    return float(b), float(se)


def epoch_seconds(times: pd.Series) -> np.ndarray:
    """Zaman damgalarını saniye cinsinden sayıya çevirir (birimden bağımsız)."""
    return (times - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()


def _flag_duplicates(df: pd.DataFrame) -> np.ndarray:
    """Zaman, mesafe ve büyüklük olarak birbirine çok yakın kayıtları (aynı olayın tekrarı) bulur."""
    t = epoch_seconds(df["time_utc"])
    lat, lon, mag = df["latitude"].to_numpy(), df["longitude"].to_numpy(), df["magnitude"].to_numpy()
    dup = np.zeros(len(df), dtype=bool)
    for k in range(1, 4):  # her kaydı sonraki 3 kayıtla karşılaştır
        dt = t[k:] - t[:-k]
        dd = haversine_km(lat[:-k], lon[:-k], lat[k:], lon[k:])
        dm = np.abs(mag[k:] - mag[:-k])
        hit = (dt <= C.DUP_TIME_SEC) & (dd <= C.DUP_DIST_KM) & (dm <= C.DUP_MAG_DIFF)
        dup[k:] |= hit
    return dup


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    steps = []

    def log(name, desc, before, after):
        steps.append({"adım": name, "açıklama": desc, "önce": before, "sonra": after, "silinen": before - after})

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
    df["depth_km"] = df["depth_km"].clip(lower=0)
    df = df[df["depth_km"] <= C.MAX_DEPTH_KM]
    log("Derinlik", f"{C.MAX_DEPTH_KM:.0f} km'den derin (bölge için fiziksel olarak şüpheli) kayıtlar silindi", n, len(df))

    n = len(df)
    df = df.sort_values("time_utc").reset_index(drop=True)
    df = df[~_flag_duplicates(df)].reset_index(drop=True)
    log("Yakın tekrar", f"{C.DUP_TIME_SEC:.0f} sn, {C.DUP_DIST_KM:.0f} km ve {C.DUP_MAG_DIFF} büyüklük içinde "
        "tekrar eden kayıtlar (farklı kurumların aynı olayı) silindi", n, len(df))

    # --- Büyüklük türleri ---
    df["mag_type"] = df["mag_type"].astype(str).str.lower().str.strip()
    df["mag_group"] = df["mag_type"].map(MAG_GROUPS).fillna("Diğer / belirsiz")

    # --- Derinlik kalitesi: katalogda sabitlenmiş (çözülememiş) derinlikler ---
    df["fixed_depth"] = df["depth_km"].isin(FIXED_DEPTHS)

    # --- Mc ---
    mc = magnitude_of_completeness(df["magnitude"].to_numpy())
    n = len(df)
    pre_mc = pd.DataFrame({"magnitude": df["magnitude"].to_numpy(),
                           "yil": df["time_utc"].dt.tz_convert("Europe/Istanbul").dt.year.to_numpy(),
                           "mag_group": df["mag_group"].to_numpy()})
    df = df[df["magnitude"] >= mc - 1e-9].reset_index(drop=True)
    log("Tamamlanmışlık (Mc)", f"Mc = {mc:.1f}; altındaki depremler analizden çıkarıldı", n, len(df))

    # --- Türetilmiş öznitelikler ---
    local = df["time_utc"].dt.tz_convert("Europe/Istanbul")
    df["yil"] = local.dt.year
    df["ay"] = local.dt.month
    df["saat"] = local.dt.hour
    df["mevsim"] = df["ay"].map(SEASONS)
    df["gun_dilimi"] = pd.cut(df["saat"], [-1, 5, 11, 17, 23], labels=["Gece (00-06)", "Sabah (06-12)",
                                                                       "Öğleden sonra (12-18)", "Akşam (18-24)"]).astype(str)
    df["donem"] = pd.cut(df["yil"], [1989, 1999, 2009, 2019, 2100],
                         labels=["1990-1999", "2000-2009", "2010-2019", "2020+"]).astype(str)
    df["derinlik_sinifi"] = pd.cut(df["depth_km"], DEPTH_BINS, labels=DEPTH_LABELS, right=False).astype(str)
    df.loc[df["fixed_depth"], "derinlik_sinifi"] = FIXED_DEPTH_LABEL
    df["buyukluk_sinifi"] = pd.cut(df["magnitude"], MAG_BINS, labels=MAG_LABELS, right=False).astype(str)
    df["onceki_olaydan_saat"] = df["time_utc"].diff().dt.total_seconds() / 3600

    b, b_se = b_value(df["magnitude"].to_numpy(), mc)
    report = {
        "steps": steps,
        "mc": mc,
        "b_value": b,
        "b_se": b_se,
        "n_raw": n0,
        "n_clean": len(df),
        "fixed_depth_ratio": float(df["fixed_depth"].mean()),
    }
    return df, report, pre_mc


def yearly_mc(pre_mc: pd.DataFrame) -> pd.DataFrame:
    """Yıllara göre Mc: ağın gelişimiyle Mc'nin zamanla nasıl değiştiğini gösterir."""
    rows = []
    for y, g in pre_mc.groupby("yil"):
        if len(g) >= 50:
            rows.append({"yil": int(y), "mc": magnitude_of_completeness(g["magnitude"].to_numpy()), "n": len(g)})
    return pd.DataFrame(rows)
