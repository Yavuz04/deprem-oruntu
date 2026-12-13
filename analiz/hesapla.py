"""TÜM ANALİZ ZİNCİRİ: ham katalogdan sitenin kullandığı tablolara giden adımlar sırayla burada.

    ham katalog
       │  ADIM 1  on_isleme.preprocess        temizleme, Mc, öznitelikler
       ▼
    temiz katalog (df)
       │  ADIM 2  artci.gardner_knopoff        ana şok / artçı / öncü etiketi
       │          artci.mainshock_stats        ana şok tablosu (ms)
       ▼
    ana şoklar (ms)
       │  ADIM 3  kumeleme.run_dbscan          her ana şoka deprem bölgesi
       ▼
    sonuç: df, ms, meta, pre_mc      (ADIM 4, birliktelik kuralları, sayfada kullanıcının seçtiği
                                      eşiklerle anında çalışır: analiz/kurallar.py)

Site her veri güncellemesinde run_pipeline'ı çağırır (birkaç saniye sürer).
Bu dosya doğrudan çalıştırılırsa yedek (çevrimdışı) mod için sonuçları data/processed/ içine yazar:
    python -m analiz.hesapla
"""
import json
from datetime import datetime

import pandas as pd

from . import ayarlar as C
from .artci import gardner_knopoff, mainshock_stats
from .kumeleme import name_clusters, run_dbscan
from .on_isleme import preprocess


def run_pipeline(raw: pd.DataFrame, source_name: str):
    """Ham katalogu alır, tüm adımları sırayla çalıştırır. Döner: (df, ms, meta, pre_mc)

    df      temiz katalog, her depremin olay türüyle (Ana şok / Artçı / Öncü)
    ms      ana şok tablosu, her ana şokun deprem bölgesiyle
    meta    özet bilgiler (kaynak, tarih aralığı, Mc, temizleme adımları...)
    pre_mc  Mc filtresinden önceki büyüklükler (histogram için)
    """
    df, report, pre_mc = preprocess(raw)                               # ADIM 1
    df = gardner_knopoff(df)                                           # ADIM 2
    ms = mainshock_stats(df)
    labels = run_dbscan(ms, C.DEFAULT_EPS_KM, C.DEFAULT_MIN_SAMPLES)   # ADIM 3
    names = name_clusters(ms, labels)
    ms["kume"] = labels                                                # küme numarası (-1 = gürültü)
    ms["bolge"] = [names[l] for l in labels]                           # küme adı ("Van", "Düzce"...)
    meta = {
        "kaynak": source_name,
        "olusturma": datetime.now().isoformat(timespec="seconds"),
        "ilk_olay": str(df["time_utc"].min()),
        "son_olay": str(df["time_utc"].max()),
        "mc": report["mc"],
        "sabit_derinlik_orani": report["fixed_depth_ratio"],
        "n_ham": report["n_raw"],
        "n_temiz": report["n_clean"],
        "adimlar": report["steps"],
        "varsayilan_eps_km": C.DEFAULT_EPS_KM,
        "varsayilan_min_samples": C.DEFAULT_MIN_SAMPLES,
        "olay_turu_sayilari": {k: int(v) for k, v in df["olay_turu"].value_counts().items()},
    }
    return df, ms, meta, pre_mc


# ---------------------------------------------------------------- Yedek veriyi üretme
def load_raw() -> tuple[pd.DataFrame, str]:
    """Ham katalog: AFAD arşivi varsa birleşik katalog + AFAD, yoksa yalnızca projeyle gelen katalog."""
    from veri_kaynaklari import afad
    if afad.archive_exists():
        return afad.load_catalog()
    return pd.read_parquet(C.DEFAULT_RAW), "USGS + EMSC + ISC birleşik Türkiye kataloğu"


def main():
    """Hesapları bir kez yapıp data/processed/ içine yazar (AFAD'a ulaşılamazsa site bunları açar)."""
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw, source_name = load_raw()
    print(f"Kaynak: {source_name} ({len(raw)} kayıt)")
    df, ms, meta, pre_mc = run_pipeline(raw, source_name)
    pre_mc.to_parquet(C.PRE_MC_FILE, index=False)
    df.to_parquet(C.CLEAN_FILE, index=False)
    ms.to_parquet(C.MAINSHOCK_STATS_FILE, index=False)
    C.META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Bitti: {len(df)} deprem, {len(ms)} ana şok, {ms['kume'].max() + 1} DBSCAN bölgesi.")


if __name__ == "__main__":
    main()
