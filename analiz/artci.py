"""ADIM 2 · ARTÇI ANALİZİ: her depremi "ana şok", "artçı" veya "öncü" olarak etiketler (Gardner-Knopoff 1974).

Neden gerekli? Kümeleme ve birliktelik kuralları kayıtların birbirinden bağımsız olduğunu varsayar.
Büyük bir depremin yüzlerce artçısı bu varsayımı bozar; bu yüzden sonraki adımlar yalnızca ana şoklarla yapılır.

Fikir: Her depremin büyüklüğüne bağlı bir "etki alanı" vardır: belli bir mesafe (km) ve belli bir süre (gün).
Büyük deprem → daha geniş alan, daha uzun süre. Bu alana düşen daha küçük depremler o depremin artçısıdır.
"""
import numpy as np
import pandas as pd

from .cografya import haversine_km
from .on_isleme import epoch_seconds

# Öncüler için en fazla 30 gün geriye bakılır. Tam pencere geriye de uygulanınca (M7+'da ~950 gün) aylar
# önceki bağımsız depremler de "öncü" sayılıyordu.
FORESHOCK_MAX_DAYS = 30.0


def gk_window(m):
    """Gardner-Knopoff penceresi: M büyüklüğündeki bir deprem için (mesafe km, süre gün).

    Katsayılar Gardner ve Knopoff'un (1974) makalesinden. Örnek: M6 → yaklaşık 53 km ve 500 gün.
    """
    m = np.asarray(m, dtype=float)
    dist = 10 ** (0.1238 * m + 0.983)
    days = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    return dist, days


def gardner_knopoff(df: pd.DataFrame) -> pd.DataFrame:
    """Her depreme 'olay_turu' (Ana şok / Artçı / Öncü) ve 'dizi_id' (bağlı olduğu ana şok) ekler.

    Algoritma:
      1. Depremler BÜYÜKTEN KÜÇÜĞE dolaşılır.
      2. Henüz bir diziye atanmamış her deprem ANA ŞOK kabul edilir.
      3. Onun penceresine (mesafe ≤ L, zaman ≤ T) düşen ve ondan küçük depremler:
           sonra olduysa → ARTÇI, önce olduysa → ÖNCÜ
      4. Atanan depremler bir daha ana şok olamaz.
    """
    df = df.sort_values("time_utc").reset_index(drop=True)
    t = epoch_seconds(df["time_utc"]) / 86400.0          # zaman (gün)
    lat, lon, mag = df["latitude"].to_numpy(), df["longitude"].to_numpy(), df["magnitude"].to_numpy()
    L, T = gk_window(mag)                                 # her deprem için pencere

    n = len(df)
    seq = np.full(n, -1)                  # bağlı olduğu ana şokun satır numarası (-1: henüz atanmadı)
    kind = np.full(n, "", dtype=object)   # olay türü
    for i in np.argsort(-mag, kind="stable"):            # ★ 1. büyükten küçüğe
        if seq[i] != -1:                                  # başka bir depremin artçısı/öncüsü zaten
            continue
        seq[i], kind[i] = i, "Ana şok"                    # ★ 2. yeni ana şok
        # Zaman penceresindeki depremler (tablo zamana göre sıralı olduğu için ikili arama ile hızlı bulunur)
        lo = np.searchsorted(t, t[i] - min(T[i], FORESHOCK_MAX_DAYS), side="left")
        hi = np.searchsorted(t, t[i] + T[i], side="right")
        idx = np.arange(lo, hi)
        idx = idx[(seq[idx] == -1) & (mag[idx] <= mag[i])]   # atanmamış ve daha küçük olanlar
        if len(idx) == 0:
            continue
        idx = idx[haversine_km(lat[i], lon[i], lat[idx], lon[idx]) <= L[i]]   # ★ 3. mesafe penceresinde
        seq[idx] = i
        kind[idx] = np.where(t[idx] >= t[i], "Artçı", "Öncü")

    df["dizi_id"] = seq
    df["olay_turu"] = kind
    return df


def mainshock_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Ana şok tablosu: her ana şok bir satır + artçı sayısı, en büyük artçı, dizi süresi, artçı sınıfı.

    Kümeleme ve birliktelik kuralları bu tabloyla yapılır.
    """
    keep = ["dizi_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude", "mag_group",
            "yil", "mevsim", "gun_dilimi", "donem", "derinlik_sinifi", "buyukluk_sinifi"]
    ms = df[df["olay_turu"] == "Ana şok"][[c for c in keep if c in df.columns]].copy()
    # Her dizideki artçıları say
    af = df[df["olay_turu"] == "Artçı"]
    g = af.groupby("dizi_id").agg(artci_sayisi=("magnitude", "size"),
                                  en_buyuk_artci=("magnitude", "max"),
                                  son_artci=("time_utc", "max"))
    fs = df[df["olay_turu"] == "Öncü"].groupby("dizi_id").size().rename("oncu_sayisi")
    ms = ms.join(g, on="dizi_id").join(fs, on="dizi_id")
    ms["artci_sayisi"] = ms["artci_sayisi"].fillna(0).astype(int)    # artçısı olmayan → 0
    ms["oncu_sayisi"] = ms["oncu_sayisi"].fillna(0).astype(int)
    ms["dizi_suresi_gun"] = (ms["son_artci"] - ms["time_utc"]).dt.total_seconds() / 86400
    # Birliktelik kuralları için artçı sayısı da sınıflara ayrılır
    ms["artci_sinifi"] = pd.cut(ms["artci_sayisi"], [-1, 0, 9, np.inf],
                                labels=["Artçı yok", "Az artçı (1-9)", "Çok artçı (10+)"]).astype(str)
    return ms.drop(columns=["son_artci"]).reset_index(drop=True)


def aftershocks_by_mag(ms: pd.DataFrame, min_mag: float = 3.5, bin_w: float = 0.5, top: float = 7.0,
                       min_n: int = 3) -> pd.DataFrame:
    """Büyüklük aralığına göre ortalama artçı sayısı ("büyük depremler daha çok artçı üretir" grafiği).

    Aralıklar 0,5 genişliğinde (3,5–3,9 / 4,0–4,4 ...); 7 ve üstü tek aralık.
    En az 3 ana şoku olan aralıklar döner (tek depremin ortalaması yanıltıcı olur).
    Sütunlar: alt (aralığın alt sınırı), ana_sok (aralıktaki ana şok sayısı), ortalama_artci.
    """
    d = ms[ms["magnitude"] >= min_mag]
    alt = (np.floor(d["magnitude"] / bin_w + 1e-9) * bin_w).clip(upper=top).round(1).rename("alt")
    g = d.groupby(alt)["artci_sayisi"].agg(ana_sok="size", ortalama_artci="mean").reset_index()
    return g[g["ana_sok"] >= min_n].reset_index(drop=True)


def sequence_aftershocks(df: pd.DataFrame, main) -> pd.DataFrame:
    """Bir ana şokun artçıları; 'gun' sütunu = ana şoktan kaç gün sonra olduğu."""
    seq = df[(df["dizi_id"] == main.dizi_id) & (df["olay_turu"] == "Artçı")].copy()
    seq["gun"] = (seq["time_utc"] - main.time_utc).dt.total_seconds() / 86400
    return seq


def daily_counts(seq: pd.DataFrame, n_days: int) -> pd.Series:
    """İlk n_days gün için her gündeki artçı sayısı (0. indeks = ilk 24 saat; artçısız günler 0)."""
    daily = seq[seq["gun"] < n_days].groupby(np.floor(seq["gun"]).astype(int)).size()
    return daily.reindex(range(0, n_days), fill_value=0)
