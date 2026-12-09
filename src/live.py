"""Yeni gelen depremleri geçmişte bulunan örüntülerle yorumlar (Canlı Takip sayfası)."""
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from . import config as C
from .clustering import NOISE
from .config import EARTH_RADIUS_KM
from .decluster import gk_window, productivity_fit
from .geo import haversine_km
from .preprocess import MAG_BINS, MAG_LABELS


OUTSIDE = "Çalışma alanı dışında"


def in_study_area(events: pd.DataFrame) -> pd.Series:
    """Deprem analiz kataloğunun kapsadığı kutunun (enlem/boylam sınırları) içinde mi?"""
    return (events["latitude"].between(C.LAT_MIN, C.LAT_MAX)
            & events["longitude"].between(C.LON_MIN, C.LON_MAX))


def assign_region(events: pd.DataFrame, ms: pd.DataFrame, eps_km: float) -> list[str]:
    """Her depremi, eps km içindeki en yakın kümelenmiş ana şokun bölgesine atar.
    Çalışma alanı dışındaki depremler (ör. İran'ın içleri) için kataloğun bir şey söylemesi mümkün değil; onlar
    "dağınık sismisite" değil, ayrıca "Çalışma alanı dışında" olarak etiketlenir."""
    inside = in_study_area(events).to_numpy()
    core = ms[ms["kume"] >= 0]
    if core.empty or events.empty:
        return [NOISE if ok else OUTSIDE for ok in inside]
    tree = BallTree(np.radians(core[["latitude", "longitude"]].to_numpy()), metric="haversine")
    d, i = tree.query(np.radians(events[["latitude", "longitude"]].to_numpy()), k=1)
    d_km = d[:, 0] * EARTH_RADIUS_KM
    names = core["bolge"].to_numpy()[i[:, 0]]
    return [OUTSIDE if not ok else (n if dk <= eps_km else NOISE) for n, dk, ok in zip(names, d_km, inside)]


def aftershock_link(events: pd.DataFrame, ms: pd.DataFrame) -> pd.DataFrame:
    """Gardner-Knopoff penceresine göre her depremin bağlı olabileceği en büyük önceki depremi bulur.

    Aday olarak hem arşivdeki ana şoklar hem de bu listedeki daha büyük depremler kullanılır
    (arşiv henüz güncellenmemiş olsa bile az önceki büyük bir deprem hesaba katılsın diye).
    """
    cand = pd.concat([
        ms[["time_utc", "latitude", "longitude", "magnitude"]].assign(etiket=None),
        events[["time_utc", "latitude", "longitude", "magnitude"]].assign(etiket=None),
    ], ignore_index=True).drop_duplicates(subset=["time_utc", "latitude", "longitude"])
    horizon = events["time_utc"].min() - pd.Timedelta(days=1100)   # en uzun GK penceresi ~1000 gün
    cand = cand[cand["time_utc"] >= horizon].reset_index(drop=True)
    L, T = gk_window(cand["magnitude"].to_numpy())
    out = []
    for e in events.itertuples():
        dt = (e.time_utc - cand["time_utc"]).dt.total_seconds().to_numpy() / 86400
        dist = haversine_km(e.latitude, e.longitude, cand["latitude"].to_numpy(), cand["longitude"].to_numpy())
        ok = (dt > 0) & (dt <= T) & (dist <= L) & (cand["magnitude"].to_numpy() > e.magnitude)
        if ok.any():
            j = np.flatnonzero(ok)[np.argmax(cand["magnitude"].to_numpy()[ok])]
            out.append({"durum": "Muhtemel artçı", "ana_sok_zaman": cand.at[j, "time_utc"],
                        "ana_sok_m": float(cand.at[j, "magnitude"]), "ana_soka_km": float(dist[j]),
                        "ana_soktan_gun": float(dt[j])})
        else:
            out.append({"durum": "Bağımsız", "ana_sok_zaman": pd.NaT, "ana_sok_m": np.nan,
                        "ana_soka_km": np.nan, "ana_soktan_gun": np.nan})
    return pd.DataFrame(out, index=events.index)


def expectations(ms: pd.DataFrame):
    """Geçmiş veriden: büyüklük sınıfına göre artçı olasılıkları ve üretkenlik doğrusu."""
    tab = pd.crosstab(ms["buyukluk_sinifi"], ms["artci_sinifi"], normalize="index")
    _, a, alpha = productivity_fit(ms)
    return tab, a, alpha


def mag_class(m: float) -> str:
    return str(pd.cut([m], MAG_BINS, labels=MAG_LABELS, right=False)[0])


def region_history(ms: pd.DataFrame, region: str) -> dict:
    r = ms[ms["bolge"] == region]
    if r.empty:
        return {}
    big = r.sort_values("magnitude").iloc[-1]
    return {"ana_sok": len(r), "en_buyuk": float(big.magnitude), "en_buyuk_tarih": f"{big.time_utc:%Y-%m-%d}",
            "medyan_derinlik": float(r["depth_km"].median()), "m5_ustu": int((r["magnitude"] >= 5).sum())}
