"""Ana şok / artçı ayrıştırma (Gardner-Knopoff 1974) ve basit artçı özetleri."""
import numpy as np
import pandas as pd

from .geo import haversine_km
from .preprocess import epoch_seconds

# Öncü penceresi: ana şoktan önceki olaylar için zaman penceresi en fazla bu kadar gün. Tam Gardner-Knopoff
# penceresi geriye doğru da uygulanınca (M7+'da ~950 gün) aylar/yıllar önceki bağımsız depremler "öncü"
# sayılıyor ve öncü oranı şişiyordu. Daha önceki olaylar etiketlenmez, bağımsız kalır.
FORESHOCK_MAX_DAYS = 30.0


def gk_window(m):
    """Gardner-Knopoff (1974) uzay-zaman penceresi: (mesafe km, süre gün)."""
    m = np.asarray(m, dtype=float)
    dist = 10 ** (0.1238 * m + 0.983)
    days = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    return dist, days


def gardner_knopoff(df: pd.DataFrame, window_scale: float = 1.0) -> pd.DataFrame:
    """Her depremi ana şok, artçı veya öncü olarak etiketler.

    Algoritma: depremler büyükten küçüğe dolaşılır. Henüz bir dizinin parçası olmayan
    her deprem ana şok kabul edilir; onun penceresine (mesafe ≤ L(M), zaman ≤ T(M))
    düşen ve kendisinden küçük olan depremler, sonrasındaysa artçı, öncesindeyse öncü
    olarak işaretlenir. Geriye doğru (öncü) pencere en fazla FORESHOCK_MAX_DAYS gündür.
    """
    df = df.sort_values("time_utc").reset_index(drop=True)
    t = epoch_seconds(df["time_utc"]) / 86400.0
    lat, lon, mag = df["latitude"].to_numpy(), df["longitude"].to_numpy(), df["magnitude"].to_numpy()
    L, T = gk_window(mag)
    L, T = L * window_scale, T * window_scale

    n = len(df)
    seq = np.full(n, -1)          # ait olduğu dizinin (ana şokun) satır numarası
    kind = np.full(n, "", dtype=object)
    for i in np.argsort(-mag, kind="stable"):
        if seq[i] != -1:
            continue
        seq[i], kind[i] = i, "Ana şok"
        lo = np.searchsorted(t, t[i] - min(T[i], FORESHOCK_MAX_DAYS), side="left")
        hi = np.searchsorted(t, t[i] + T[i], side="right")
        idx = np.arange(lo, hi)
        idx = idx[(seq[idx] == -1) & (mag[idx] <= mag[i])]
        if len(idx) == 0:
            continue
        idx = idx[haversine_km(lat[i], lon[i], lat[idx], lon[idx]) <= L[i]]
        seq[idx] = i
        kind[idx] = np.where(t[idx] >= t[i], "Artçı", "Öncü")

    df["dizi_id"] = seq
    df["olay_turu"] = kind
    return df


def mainshock_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Her ana şok için artçı sayısı, en büyük artçı ve dizi süresi."""
    keep = ["dizi_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude", "mag_group",
            "yil", "mevsim", "gun_dilimi", "donem", "derinlik_sinifi", "buyukluk_sinifi"]
    ms = df[df["olay_turu"] == "Ana şok"][[c for c in keep if c in df.columns]].copy()
    af = df[df["olay_turu"] == "Artçı"]
    g = af.groupby("dizi_id").agg(artci_sayisi=("magnitude", "size"),
                                  en_buyuk_artci=("magnitude", "max"),
                                  son_artci=("time_utc", "max"))
    fs = df[df["olay_turu"] == "Öncü"].groupby("dizi_id").size().rename("oncu_sayisi")
    ms = ms.join(g, on="dizi_id").join(fs, on="dizi_id")
    ms["artci_sayisi"] = ms["artci_sayisi"].fillna(0).astype(int)
    ms["oncu_sayisi"] = ms["oncu_sayisi"].fillna(0).astype(int)
    ms["dizi_suresi_gun"] = (ms["son_artci"] - ms["time_utc"]).dt.total_seconds() / 86400
    ms["artci_sinifi"] = pd.cut(ms["artci_sayisi"], [-1, 0, 9, np.inf],
                                labels=["Artçı yok", "Az artçı (1-9)", "Çok artçı (10+)"]).astype(str)
    return ms.drop(columns=["son_artci"]).reset_index(drop=True)


def aftershocks_by_mag(ms: pd.DataFrame, min_mag: float = 3.5, bin_w: float = 0.5, top: float = 7.0,
                       min_n: int = 3) -> pd.DataFrame:
    """Büyüklük aralığına göre ortalama artçı sayısı (0,5'lik aralıklar; top ve üstü tek aralık).

    Sütunlar: alt (aralığın alt sınırı), ana_sok (o aralıktaki ana şok sayısı), ortalama_artci.
    En az min_n ana şoku olan aralıklar döner (tek bir depremin ortalaması yanıltıcı olur).
    """
    d = ms[ms["magnitude"] >= min_mag]
    alt = (np.floor(d["magnitude"] / bin_w + 1e-9) * bin_w).clip(upper=top).round(1).rename("alt")
    g = d.groupby(alt)["artci_sayisi"].agg(ana_sok="size", ortalama_artci="mean").reset_index()
    return g[g["ana_sok"] >= min_n].reset_index(drop=True)
