"""Ana şok / artçı ayrıştırma (Gardner-Knopoff 1974) ve artçı örüntüleri (Omori, Båth, üretkenlik)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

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
    """Her ana şok için artçı sayısı, en büyük artçı, Båth farkı ve dizi süresi."""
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
    ms["bath_farki"] = ms["magnitude"] - ms["en_buyuk_artci"]
    ms["dizi_suresi_gun"] = (ms["son_artci"] - ms["time_utc"]).dt.total_seconds() / 86400
    ms["artci_sinifi"] = pd.cut(ms["artci_sayisi"], [-1, 0, 9, np.inf],
                                labels=["Artçı yok", "Az artçı (1-9)", "Çok artçı (10+)"]).astype(str)
    return ms.drop(columns=["son_artci"]).reset_index(drop=True)


def productivity_fit(ms: pd.DataFrame, min_mag: float = 3.5, bin_w: float = 0.5):
    """log10(ortalama artçı sayısı) = a + alpha * M  doğrusal ilişkisi (üretkenlik yasası)."""
    d = ms[ms["magnitude"] >= min_mag].copy()
    d["bin"] = (np.floor(d["magnitude"] / bin_w) * bin_w).round(1)
    g = d.groupby("bin").agg(ortalama_artci=("artci_sayisi", "mean"), n=("artci_sayisi", "size")).reset_index()
    g = g[(g["n"] >= 3) & (g["ortalama_artci"] > 0)]
    if len(g) < 2:
        return g, np.nan, np.nan
    alpha, a = np.polyfit(g["bin"] + bin_w / 2, np.log10(g["ortalama_artci"]), 1)
    return g, float(a), float(alpha)


def fit_omori(days_after: np.ndarray, t_start: float = 0.0, t_end: float | None = None) -> dict:
    """Değiştirilmiş Omori yasası n(t) = K / (t + c)^p için en çok olabilirlik kestirimi (Ogata 1983)."""
    t = np.asarray(days_after, dtype=float)
    t = t[t > t_start]
    if t_end is None:
        t_end = float(t.max()) if len(t) else 1.0
    t = t[t <= t_end]
    N = len(t)
    if N < 20:
        return {"ok": False, "N": N}

    def integral(c, p):
        if abs(p - 1) < 1e-6:
            return np.log((t_end + c) / (t_start + c))
        return ((t_end + c) ** (1 - p) - (t_start + c) ** (1 - p)) / (1 - p)

    def nll(x):
        c, p = np.exp(x[0]), x[1]
        A = integral(c, p)
        if A <= 0 or not np.isfinite(A):
            return 1e12
        K = N / A
        return -(N * np.log(K) - p * np.log(t + c).sum() - K * A)

    best = None
    bounds = [(np.log(1e-4), np.log(5.0)), (0.3, 3.0)]  # fiziksel olarak makul aralıklar
    for c0 in (0.01, 0.1, 1.0):
        r = minimize(nll, x0=[np.log(c0), 1.1], method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    c, p = float(np.exp(best.x[0])), float(best.x[1])
    K = N / integral(c, p)
    return {"ok": True, "K": float(K), "c": c, "p": p, "N": N, "t_end": t_end}


def omori_rate(t, K, c, p):
    return K / (t + c) ** p
