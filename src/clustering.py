"""Mekânsal kümeleme: DBSCAN (haversine) ve karşılaştırma için K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .config import EARTH_RADIUS_KM
from .geo import nearest_place, to_xy_km

NOISE = "Dağınık (gürültü)"


def run_dbscan(df: pd.DataFrame, eps_km: float = 20.0, min_samples: int = 15) -> np.ndarray:
    """Haversine mesafesiyle DBSCAN. eps km cinsinden verilir, radyana çevrilir."""
    coords = np.radians(df[["latitude", "longitude"]].to_numpy())
    model = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples,
                   metric="haversine", algorithm="ball_tree")
    return model.fit_predict(coords)


def run_kmeans(df: pd.DataFrame, k: int, seed: int = 42) -> np.ndarray:
    xy = to_xy_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xy)


def name_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Her kümeye, ağırlık merkezine en yakın yerin adını verir (aynı isim çıkarsa numaralar)."""
    names, used = {}, {}
    tmp = df[["latitude", "longitude"]].copy()
    tmp["lab"] = labels
    sizes = tmp[tmp["lab"] >= 0].groupby("lab").size().sort_values(ascending=False)
    for lab in sizes.index:
        c = tmp[tmp["lab"] == lab][["latitude", "longitude"]].median()
        base = nearest_place(c["latitude"], c["longitude"])
        used[base] = used.get(base, 0) + 1
        names[lab] = base if used[base] == 1 else f"{base} {used[base]}"
    names[-1] = NOISE
    return names


def cluster_summary(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    g = df.groupby(label_col).agg(
        deprem_sayisi=("magnitude", "size"),
        ort_buyukluk=("magnitude", "mean"),
        en_buyuk=("magnitude", "max"),
        ort_derinlik_km=("depth_km", "mean"),
        medyan_derinlik_km=("depth_km", "median"),
        merkez_enlem=("latitude", "median"),
        merkez_boylam=("longitude", "median"),
    ).reset_index()
    return g.sort_values("deprem_sayisi", ascending=False).round(2)


def quality_scores(df: pd.DataFrame, labels: np.ndarray, sample: int = 6000, seed: int = 0) -> dict:
    """Silhouette (yüksek iyi) ve Davies-Bouldin (düşük iyi). Gürültü noktaları dahil edilmez."""
    mask = labels >= 0
    if len(np.unique(labels[mask])) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan}
    xy = to_xy_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())[mask]
    lab = labels[mask]
    rng = np.random.default_rng(seed)
    if len(lab) > sample:
        idx = rng.choice(len(lab), sample, replace=False)
        xy, lab = xy[idx], lab[idx]
    return {"silhouette": float(silhouette_score(xy, lab)),
            "davies_bouldin": float(davies_bouldin_score(xy, lab))}


def k_distance(df: pd.DataFrame, k: int) -> np.ndarray:
    """eps seçimi için k-mesafe grafiği verisi (her noktanın k. komşusuna uzaklığı, km, sıralı)."""
    from sklearn.neighbors import BallTree
    coords = np.radians(df[["latitude", "longitude"]].to_numpy())
    tree = BallTree(coords, metric="haversine")
    d, _ = tree.query(coords, k=k + 1)
    return np.sort(d[:, -1] * EARTH_RADIUS_KM)
