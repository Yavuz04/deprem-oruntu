"""Ham katalogdan sitenin kullandığı tüm tablolara giden hesaplama zinciri.

Hem çevrimdışı (python -m src.build) hem canlı modda (site her güncellemede) aynı fonksiyon çalışır.
Tamamı birkaç saniye sürer.
"""
from datetime import datetime

import pandas as pd

from .clustering import name_clusters, run_dbscan
from .decluster import gardner_knopoff, mainshock_stats
from .preprocess import preprocess

DEFAULT_EPS_KM = 15.0
DEFAULT_MIN_SAMPLES = 20


def run_pipeline(raw: pd.DataFrame, source_name: str):
    df, report, pre_mc = preprocess(raw)
    df = gardner_knopoff(df)
    ms = mainshock_stats(df)
    labels = run_dbscan(ms, DEFAULT_EPS_KM, DEFAULT_MIN_SAMPLES)
    names = name_clusters(ms, labels)
    ms["kume"] = labels
    ms["bolge"] = [names[l] for l in labels]
    meta = {
        "kaynak": source_name,
        "olusturma": datetime.now().isoformat(timespec="seconds"),
        "ilk_olay": str(df["time_utc"].min()),
        "son_olay": str(df["time_utc"].max()),
        "mc": report["mc"],
        "b_degeri": report["b_value"],
        "b_hata": report["b_se"],
        "sabit_derinlik_orani": report["fixed_depth_ratio"],
        "n_ham": report["n_raw"],
        "n_temiz": report["n_clean"],
        "adimlar": report["steps"],
        "varsayilan_eps_km": DEFAULT_EPS_KM,
        "varsayilan_min_samples": DEFAULT_MIN_SAMPLES,
        "olay_turu_sayilari": {k: int(v) for k, v in df["olay_turu"].value_counts().items()},
    }
    return df, ms, meta, pre_mc
