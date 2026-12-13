"""İLİM SAYFASI HESAPLARI: seçilen il merkezinin çevresindeki depremlerin özeti.

Buradaki her şey geçmiş verinin betimlemesidir (sayım, en büyükler, yıllara göre dağılım);
tahmin, olasılık veya risk değeri üretilmez.
"""
import numpy as np
import pandas as pd

from . import ayarlar as C
from .cografya import haversine_km
from .kumeleme import NOISE

# ---------------------------------------------------------------- İl adları (Türkçe sıralama ve arama)
_ALFABE = "abcçdefgğhıijklmnoöprsştuüvyz"
_ASCII = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _tr_kucuk(s: str) -> str:
    """Türkçe küçük harf: I → ı, İ → i (Python'un str.lower()'ı bunları yanlış çevirir)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def _tr_sira(s: str) -> list[int]:
    """Türk alfabesine göre sıralama anahtarı (Python'un varsayılanı Ç, Ş, İ, Ö, Ü'yü sona atar)."""
    return [_ALFABE.index(ch) if ch in _ALFABE else 100 + ord(ch) for ch in _tr_kucuk(s)]


ILLER = sorted(C.IL_MERKEZLERI, key=_tr_sira)                       # seçim listesi, alfabetik
_ILLER_SADE = {_tr_kucuk(ad).translate(_ASCII): ad for ad in ILLER}   # "sanliurfa" → "Şanlıurfa"


def il_bul(ad: str | None) -> str | None:
    """Bağlantıdaki (?il=...) il adını listedeki ada çevirir. 'bolu', 'Istanbul', 'sanliurfa' de bulunur.
    Bulunamazsa None."""
    if not ad:
        return None
    if ad in C.IL_MERKEZLERI:
        return ad
    sade = _tr_kucuk(ad.strip()).translate(_ASCII)
    return _ILLER_SADE.get(sade) or _ILLER_SADE.get(ad.strip().lower().translate(_ASCII))


# ---------------------------------------------------------------- Mekânsal süzme
def yaricap_ici(d: pd.DataFrame, lat: float, lon: float, r_km: float) -> pd.DataFrame:
    """Noktaya r_km'den yakın depremler; 'uzaklik_km' sütunu eklenir."""
    dist = haversine_km(lat, lon, d["latitude"].to_numpy(), d["longitude"].to_numpy())
    mask = dist <= r_km
    return d.loc[mask].assign(uzaklik_km=dist[mask])


def daire(lat: float, lon: float, r_km: float, n: int = 181) -> tuple[np.ndarray, np.ndarray]:
    """Haritaya çizilecek r_km yarıçaplı çemberin noktaları (enlem dizisi, boylam dizisi)."""
    brg = np.linspace(0, 2 * np.pi, n)        # 0°'den 360°'ye yönler
    d = r_km / C.EARTH_RADIUS_KM
    la, lo = np.radians(lat), np.radians(lon)
    la2 = np.arcsin(np.sin(la) * np.cos(d) + np.cos(la) * np.sin(d) * np.cos(brg))
    lo2 = lo + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(la), np.cos(d) - np.sin(la) * np.sin(la2))
    return np.degrees(la2), np.degrees(lo2)


def alan_disina_tasiyor(lat: float, lon: float, r_km: float) -> bool:
    """Çemberin bir kısmı çalışma alanının (enlem/boylam kutusunun) dışında mı?"""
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

    Döner: ([(bölge, sayı), ...] büyükten küçüğe, en_fazla'dan sonrası "Diğer bölgeler"de; dağınık ana şok sayısı)
    """
    say = ana["bolge"].value_counts()
    daginik = int(say.get(NOISE, 0))
    say = say.drop(NOISE, errors="ignore")
    parcalar = [(ad, int(n)) for ad, n in say.head(en_fazla).items()]
    if len(say) > en_fazla:
        parcalar.append(("Diğer bölgeler", int(say.iloc[en_fazla:].sum())))
    return parcalar, daginik
