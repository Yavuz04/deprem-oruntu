"""İlim sayfasının hesapları: seçilen il merkezinin çevresindeki depremlerin özeti.

Buradaki her şey geçmiş verinin betimlemesidir (sayım, en büyükler, yıllara göre dağılım); tahmin, olasılık
veya risk değeri üretilmez.
"""
import numpy as np
import pandas as pd

from . import config as C
from .clustering import NOISE
from .geo import haversine_km

# ---------------------------------------------------------------- İl adları
_ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"
_ASCII = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _tr_kucuk(s: str) -> str:
    """Türkçe küçük harf: I → ı, İ → i (str.lower() İ'yi 'i̇', I'yı 'i' yapar)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def _tr_sira(s: str) -> list[int]:
    """Türk alfabesine göre sıralama anahtarı (Python'un varsayılanı Ç, Ş, İ, Ö, Ü'yü sona atar)."""
    return [_ALFABE.index(ch) if ch in _ALFABE else 100 + ord(ch) for ch in _tr_kucuk(s)]


ILLER = sorted(C.IL_MERKEZLERI, key=_tr_sira)
_ILLER_SADE = {_tr_kucuk(ad).translate(_ASCII): ad for ad in ILLER}


def il_bul(ad: str | None) -> str | None:
    """URL'den gelen il adını listedeki ada çevirir. Büyük/küçük harf ve Türkçe karakter farkını tolere eder:
    'bolu', 'Istanbul', 'sanliurfa' de bulunur. Bulunamazsa None."""
    if not ad:
        return None
    if ad in C.IL_MERKEZLERI:
        return ad
    sade = _tr_kucuk(ad.strip()).translate(_ASCII)
    return _ILLER_SADE.get(sade) or _ILLER_SADE.get(ad.strip().lower().translate(_ASCII))


# ---------------------------------------------------------------- Mekânsal süzme
def yaricap_ici(d: pd.DataFrame, lat: float, lon: float, r_km: float) -> pd.DataFrame:
    """Noktaya r_km'den yakın depremler, 'uzaklik_km' sütunuyla."""
    dist = haversine_km(lat, lon, d["latitude"].to_numpy(), d["longitude"].to_numpy())
    mask = dist <= r_km
    return d.loc[mask].assign(uzaklik_km=dist[mask])


def daire(lat: float, lon: float, r_km: float, n: int = 181) -> tuple[np.ndarray, np.ndarray]:
    """Noktanın çevresinde r_km yarıçaplı çember (büyük daire üzerinde varış noktası formülü)."""
    brg = np.linspace(0, 2 * np.pi, n)
    d = r_km / C.EARTH_RADIUS_KM
    la, lo = np.radians(lat), np.radians(lon)
    la2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(brg))
    lo2 = lo + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(la2))
    return np.degrees(la2), np.degrees(lo2)


def alan_disina_tasiyor(lat: float, lon: float, r_km: float) -> bool:
    """Çemberin bir kısmı analiz kataloğunun kutusu (enlem/boylam sınırları) dışında mı?"""
    la, lo = daire(lat, lon, r_km, 73)
    return bool(((la < C.LAT_MIN) | (la > C.LAT_MAX) | (lo < C.LON_MIN) | (lo > C.LON_MAX)).any())


# ---------------------------------------------------------------- Özetler
def yillik_sayilar(tum: pd.DataFrame, ana: pd.DataFrame, yil0: int, yil1: int) -> pd.DataFrame:
    """Yıllara göre deprem sayısı (tüm depremler ve ana şoklar); deprem olmayan yıllar 0."""
    yillar = pd.Index(range(yil0, yil1 + 1), name="yil")
    return pd.DataFrame({"tum": tum.groupby("yil").size().reindex(yillar, fill_value=0),
                         "ana_sok": ana.groupby("yil").size().reindex(yillar, fill_value=0)}).reset_index()


def bolge_dagilimi(ana: pd.DataFrame, en_fazla: int = 5) -> tuple[list[tuple[str, int]], int]:
    """Yarıçap içindeki ana şokların DBSCAN bölgelerine dağılımı.
    (bölge, sayı) listesi (büyükten küçüğe; en_fazla'dan sonrası 'Diğer bölgeler'de) ve dağınık ana şok sayısı."""
    say = ana["bolge"].value_counts()
    daginik = int(say.get(NOISE, 0))
    say = say.drop(NOISE, errors="ignore")
    parcalar = [(ad, int(n)) for ad, n in say.head(en_fazla).items()]
    if len(say) > en_fazla:
        parcalar.append(("Diğer bölgeler", int(say.iloc[en_fazla:].sum())))
    return parcalar, daginik
