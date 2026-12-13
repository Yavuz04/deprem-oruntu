"""COĞRAFİ YARDIMCILAR: iki nokta arası mesafe, en yakın yer adı, km cinsinden düzlem koordinatı."""
import numpy as np

from .ayarlar import CITIES, EARTH_RADIUS_KM


def haversine_km(lat1, lon1, lat2, lon2):
    """İki nokta arasındaki gerçek mesafe (km).

    Enlem/boylam düz bir kâğıt değil, küre üzerinde koordinattır. Haversine formülü Dünya yüzeyi
    boyunca ölçülen en kısa mesafeyi verir. Tek nokta ya da numpy dizileri alabilir (hepsi birden hesaplanır).
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


# Referans yerlerin koordinatları bir kez diziye çevrilir (her çağrıda yeniden çevrilmesin diye)
_CITY_NAMES = list(CITIES)
_CITY_LAT = np.array([CITIES[c][0] for c in _CITY_NAMES])
_CITY_LON = np.array([CITIES[c][1] for c in _CITY_NAMES])


def nearest_place(lat, lon):
    """Verilen koordinata en yakın referans yerin adı (ör. kümeleri isimlendirmek için)."""
    d = haversine_km(lat, lon, _CITY_LAT, _CITY_LON)
    return _CITY_NAMES[int(np.argmin(d))]


def to_xy_km(lat, lon, lat0=39.0):
    """Enlem/boylamı km cinsinden düz (x, y) koordinata çevirir.

    K-Means ve silhouette düz (Öklid) mesafe kullanır. Derece ile Öklid mesafesi yanlış olur, çünkü
    Türkiye'de 1° boylam ≈ 85 km, 1° enlem ≈ 111 km. Bu yüzden önce km'ye çeviriyoruz.
    """
    x = np.radians(lon) * EARTH_RADIUS_KM * np.cos(np.radians(lat0))
    y = np.radians(lat) * EARTH_RADIUS_KM
    return np.column_stack([x, y])
