"""PROJENİN AYARLARI: dosya yolları, çalışma alanı, eşik değerleri ve yer koordinatları.

Projedeki "sihirli sayılar" burada toplanır. Bir eşiği değiştirmek isteyen başka dosyaya bakmaz.
"""
from pathlib import Path

# ---------------------------------------------------------------- Dosya yolları
ROOT = Path(__file__).resolve().parent.parent      # proje klasörü
RAW_DIR = ROOT / "data" / "raw"                    # ham veri (katalog + AFAD arşivi)
PROCESSED_DIR = ROOT / "data" / "processed"        # hazır hesaplanmış yedek tablolar
CACHE_DIR = ROOT / "data" / "cache"                # sitenin çalışırken yazdığı dosyalar (git'e girmez)

# Ana veri seti: USGS + EMSC + ISC kayıtları birleştirilmiş Türkiye kataloğu (1990-2026)
DEFAULT_RAW = RAW_DIR / "katalog_1990_2026.parquet"

# Yedek (çevrimdışı) mod için hazır sonuçlar: `python -m analiz.hesapla` üretir
CLEAN_FILE = PROCESSED_DIR / "temiz_katalog.parquet"
MAINSHOCK_STATS_FILE = PROCESSED_DIR / "anasok_istatistik.parquet"
PRE_MC_FILE = PROCESSED_DIR / "mc_oncesi_buyuklukler.parquet"
META_FILE = PROCESSED_DIR / "meta.json"

# ---------------------------------------------------------------- Çalışma alanı
# Türkiye ve yakın çevresini kapsayan enlem/boylam kutusu. Dışındaki kayıtlar analize girmez.
LAT_MIN, LAT_MAX = 35.0, 43.0
LON_MIN, LON_MAX = 25.0, 45.5

# ---------------------------------------------------------------- Veri temizleme eşikleri
MAX_DEPTH_KM = 200.0           # Türkiye'de bundan derin deprem beklenmez, hatalı kayıt sayılır
# "Yakın tekrar": aynı depremin iki farklı kurumdan gelmiş iki kaydı. Şu üç koşul birlikte sağlanırsa tekrar sayılır:
DUP_TIME_SEC = 10.0            # aralarındaki zaman farkı en fazla 10 saniye
DUP_DIST_KM = 15.0             # aralarındaki mesafe en fazla 15 km
DUP_MAG_DIFF = 0.5             # büyüklük farkı en fazla 0,5

# ---------------------------------------------------------------- DBSCAN varsayılanları
# Sitedeki varsayılan deprem bölgeleri bu iki değerle bulunur (Kümeleme sayfasında değiştirilebilir).
DEFAULT_EPS_KM = 15.0          # iki ana şokun "komşu" sayılacağı en fazla mesafe
DEFAULT_MIN_SAMPLES = 20       # bir noktanın "çekirdek" olması için eps içinde gereken en az nokta sayısı

EARTH_RADIUS_KM = 6371.0088    # Dünya yarıçapı: km ↔ radyan dönüşümü ve haversine mesafesi için

# ---------------------------------------------------------------- Yer adları
# Kümelere isim vermek için referans yerler: küme merkezine en yakın yerin adı kümenin adı olur.
CITIES = {
    "İstanbul": (41.01, 28.98), "İzmit": (40.77, 29.92), "Bursa": (40.19, 29.06),
    "Balıkesir": (39.65, 27.88), "Çanakkale": (40.15, 26.41), "Tekirdağ": (40.98, 27.51),
    "Düzce": (40.84, 31.16), "Bolu": (40.74, 31.61), "Sakarya": (40.78, 30.40),
    "Zonguldak": (41.45, 31.79), "İzmir": (38.42, 27.14), "Manisa": (38.61, 27.43),
    "Aydın": (37.85, 27.84), "Muğla": (37.22, 28.36), "Denizli": (37.78, 29.09),
    "Uşak": (38.68, 29.41), "Kütahya": (39.42, 29.98), "Afyon": (38.76, 30.54),
    "Eskişehir": (39.78, 30.52), "Isparta": (37.76, 30.55), "Burdur": (37.72, 30.29),
    "Antalya": (36.90, 30.70), "Konya": (37.87, 32.48), "Ankara": (39.93, 32.86),
    "Çankırı": (40.60, 33.62), "Çorum": (40.55, 34.95), "Tokat": (40.31, 36.55),
    "Amasya": (40.65, 35.83), "Kayseri": (38.73, 35.48), "Sivas": (39.75, 37.02),
    "Adana": (37.00, 35.32), "Osmaniye": (37.07, 36.25), "Hatay": (36.20, 36.16),
    "Kahramanmaraş": (37.58, 36.94), "Gaziantep": (37.07, 37.38), "Adıyaman": (37.76, 38.28),
    "Malatya": (38.36, 38.31), "Elazığ": (38.68, 39.22), "Tunceli": (39.11, 39.55),
    "Bingöl": (38.88, 40.50), "Erzincan": (39.75, 39.49), "Erzurum": (39.90, 41.27),
    "Muş": (38.74, 41.49), "Bitlis": (38.40, 42.11), "Van": (38.49, 43.38),
    "Ağrı": (39.72, 43.05), "Kars": (40.60, 43.10), "Hakkari": (37.58, 43.74),
    "Diyarbakır": (37.91, 40.24), "Batman": (37.88, 41.13), "Siirt": (37.93, 41.94),
    "Şanlıurfa": (37.16, 38.79), "Mersin": (36.80, 34.64), "Samsun": (41.29, 36.33),
    "Trabzon": (41.00, 39.72), "Sinop": (42.03, 35.15),
    # Komşu bölgeler (çalışma alanı bunları da kapsıyor)
    "Ege Denizi (Midilli)": (39.10, 26.55), "Ege Denizi (Sakız)": (38.37, 26.14),
    "Ege Denizi (Sisam)": (37.75, 26.98), "Ege Denizi (İstanköy)": (36.85, 27.15),
    "Ege Denizi (Rodos)": (36.43, 28.22), "Girit": (35.24, 24.81),
    "Kuzey Ege": (40.10, 25.20), "Kıbrıs": (35.13, 33.43), "Doğu Akdeniz": (35.60, 31.00),
    "Gürcistan": (41.70, 44.80), "Ermenistan": (40.18, 44.51), "İran (Tebriz)": (38.08, 46.29),
    "Irak (Musul)": (36.34, 43.13), "Suriye (Halep)": (36.20, 37.16), "Karadeniz": (42.30, 33.00),
}

# 81 il merkezi (plaka sırasıyla): İlim sayfasındaki il seçimi ve yakınlaştırılmış haritalardaki yer adları için.
IL_MERKEZLERI = {
    "Adana": (37.00, 35.32), "Adıyaman": (37.76, 38.28), "Afyonkarahisar": (38.76, 30.54),
    "Ağrı": (39.72, 43.05), "Amasya": (40.65, 35.83), "Ankara": (39.93, 32.86), "Antalya": (36.90, 30.70),
    "Artvin": (41.18, 41.82), "Aydın": (37.85, 27.84), "Balıkesir": (39.65, 27.88), "Bilecik": (40.14, 29.98),
    "Bingöl": (38.88, 40.50), "Bitlis": (38.40, 42.11), "Bolu": (40.74, 31.61), "Burdur": (37.72, 30.29),
    "Bursa": (40.19, 29.06), "Çanakkale": (40.15, 26.41), "Çankırı": (40.60, 33.62), "Çorum": (40.55, 34.95),
    "Denizli": (37.78, 29.09), "Diyarbakır": (37.91, 40.24), "Edirne": (41.68, 26.56), "Elazığ": (38.68, 39.22),
    "Erzincan": (39.75, 39.49), "Erzurum": (39.90, 41.27), "Eskişehir": (39.78, 30.52),
    "Gaziantep": (37.07, 37.38), "Giresun": (40.91, 38.39), "Gümüşhane": (40.46, 39.48),
    "Hakkari": (37.58, 43.74), "Hatay": (36.20, 36.16), "Isparta": (37.76, 30.55), "Mersin": (36.80, 34.64),
    "İstanbul": (41.01, 28.98), "İzmir": (38.42, 27.14), "Kars": (40.60, 43.10), "Kastamonu": (41.38, 33.78),
    "Kayseri": (38.73, 35.48), "Kırklareli": (41.73, 27.22), "Kırşehir": (39.15, 34.16),
    "Kocaeli": (40.77, 29.92), "Konya": (37.87, 32.48), "Kütahya": (39.42, 29.98), "Malatya": (38.36, 38.31),
    "Manisa": (38.61, 27.43), "Kahramanmaraş": (37.58, 36.94), "Mardin": (37.31, 40.74),
    "Muğla": (37.22, 28.36), "Muş": (38.74, 41.49), "Nevşehir": (38.62, 34.71), "Niğde": (37.97, 34.68),
    "Ordu": (40.98, 37.88), "Rize": (41.02, 40.52), "Sakarya": (40.78, 30.40), "Samsun": (41.29, 36.33),
    "Siirt": (37.93, 41.94), "Sinop": (42.03, 35.15), "Sivas": (39.75, 37.02), "Tekirdağ": (40.98, 27.51),
    "Tokat": (40.31, 36.55), "Trabzon": (41.00, 39.72), "Tunceli": (39.11, 39.55), "Şanlıurfa": (37.16, 38.79),
    "Uşak": (38.68, 29.41), "Van": (38.49, 43.38), "Yozgat": (39.82, 34.81), "Zonguldak": (41.45, 31.79),
    "Aksaray": (38.37, 34.03), "Bayburt": (40.26, 40.23), "Karaman": (37.18, 33.22), "Kırıkkale": (39.85, 33.51),
    "Batman": (37.88, 41.13), "Şırnak": (37.52, 42.46), "Bartın": (41.63, 32.34), "Ardahan": (41.11, 42.70),
    "Iğdır": (39.92, 44.04), "Yalova": (40.65, 29.27), "Karabük": (41.20, 32.62), "Kilis": (36.72, 37.12),
    "Osmaniye": (37.07, 36.25), "Düzce": (40.84, 31.16),
}
