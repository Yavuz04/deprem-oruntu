"""ADIM 3 · MEKÂNSAL KÜMELEME: ana şokların yoğunlaştığı deprem bölgelerini bulur.

İki yöntem karşılaştırılır:
  DBSCAN   yoğunluğa dayalı. Küme sayısını kendisi bulur, uzun/kıvrımlı (fay hattı gibi) kümeleri yakalar,
           seyrek noktaları "gürültü" olarak ayırır (etiket = -1).
  K-Means  merkeze dayalı. Küme sayısı (k) önceden verilir, kümeleri yuvarlak varsayar, gürültü kavramı yoktur.

Değerlendirme: silhouette katsayısı (-1 ile 1 arası, yüksek = kümeler sıkı ve birbirinden ayrık).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import BallTree

from .ayarlar import EARTH_RADIUS_KM
from .cografya import nearest_place, to_xy_km

NOISE = "Dağınık (gürültü)"      # DBSCAN'in -1 etiketi (hiçbir kümeye girmeyen noktalar) için gösterilen ad


def run_dbscan(df: pd.DataFrame, eps_km: float = 20.0, min_samples: int = 15) -> np.ndarray:
    """DBSCAN ile kümeleme. Her nokta için küme numarası döner (-1 = gürültü).

    Mesafe olarak haversine (küre üzerindeki gerçek mesafe) kullanılır. scikit-learn haversine'i radyan
    cinsinden istediği için eps (km) Dünya yarıçapına bölünür, koordinatlar radyana çevrilir.
    """
    coords = np.radians(df[["latitude", "longitude"]].to_numpy())
    model = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples,     # ★ km → radyan
                   metric="haversine", algorithm="ball_tree")
    return model.fit_predict(coords)


def run_kmeans(df: pd.DataFrame, k: int, seed: int = 42) -> np.ndarray:
    """K-Means ile k kümeye ayırma. K-Means Öklid mesafesi kullandığı için koordinatlar önce km'ye çevrilir."""
    xy = to_xy_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xy)


def name_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Her kümeye merkezine en yakın yerin adını verir: {küme no: ad}.

    Aynı ad iki kez çıkarsa ikinciye numara eklenir ("Van", "Van 2"). Gürültü (-1) "Dağınık (gürültü)" olur.
    """
    names, used = {}, {}
    tmp = df[["latitude", "longitude"]].copy()
    tmp["lab"] = labels
    sizes = tmp[tmp["lab"] >= 0].groupby("lab").size().sort_values(ascending=False)   # büyük kümeden başla
    for lab in sizes.index:
        c = tmp[tmp["lab"] == lab][["latitude", "longitude"]].median()       # küme merkezi (medyan)
        base = nearest_place(c["latitude"], c["longitude"])
        used[base] = used.get(base, 0) + 1
        names[lab] = base if used[base] == 1 else f"{base} {used[base]}"
    names[-1] = NOISE
    return names


def cluster_summary(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Her kümenin özeti: deprem sayısı, ortalama/en büyük büyüklük, derinlik, merkez koordinatı."""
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


def silhouette(df: pd.DataFrame, labels: np.ndarray, sample: int = 6000, seed: int = 0) -> float:
    """Silhouette katsayısı (yüksek = iyi). En az 2 küme yoksa NaN.

    - Gürültü noktaları (-1) hesaba katılmaz (onlar bir kümeye ait değil).
    - Hesap O(n²) olduğu için büyük veride rastgele 6.000 noktalık örneklem kullanılır.
    """
    mask = labels >= 0
    if len(np.unique(labels[mask])) < 2:
        return np.nan
    xy = to_xy_km(df["latitude"].to_numpy(), df["longitude"].to_numpy())[mask]
    lab = labels[mask]
    rng = np.random.default_rng(seed)
    if len(lab) > sample:
        idx = rng.choice(len(lab), sample, replace=False)
        xy, lab = xy[idx], lab[idx]
    return float(silhouette_score(xy, lab))


def k_distance(df: pd.DataFrame, k: int) -> np.ndarray:
    """eps seçimi için k-mesafe grafiğinin verisi.

    Her noktanın k. en yakın komşusuna uzaklığı (km) hesaplanıp küçükten büyüğe sıralanır. Grafiğin
    aniden dikleştiği "dirsek" noktası eps için iyi bir değerdir.
    """
    coords = np.radians(df[["latitude", "longitude"]].to_numpy())
    tree = BallTree(coords, metric="haversine")
    d, _ = tree.query(coords, k=k + 1)                 # +1: her noktanın en yakın komşusu kendisi
    return np.sort(d[:, -1] * EARTH_RADIUS_KM)
