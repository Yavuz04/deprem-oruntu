"""Çevrimdışı mod için hesapları bir kez yapıp data/processed/ klasörüne yazar.

Canlı modda (varsayılan) site bunu kendisi yapar; bu komut yalnızca AFAD'a ulaşılamadığında
kullanılacak yedek dosyaları üretmek içindir:
    python -m src.build
"""
import json

from . import config as C
from .pipeline import run_pipeline
from .preprocess import load_raw, yearly_mc


def main():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw, source_name = load_raw()
    print(f"Kaynak: {source_name} ({len(raw)} kayıt)")
    df, ms, meta, pre_mc = run_pipeline(raw, source_name)
    pre_mc.to_parquet(C.PROCESSED_DIR / "mc_oncesi_buyuklukler.parquet", index=False)
    yearly_mc(pre_mc).to_parquet(C.PROCESSED_DIR / "yillik_mc.parquet", index=False)
    df.to_parquet(C.CLEAN_FILE, index=False)
    ms.to_parquet(C.MAINSHOCK_STATS_FILE, index=False)
    C.META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Bitti: {len(df)} deprem, {len(ms)} ana şok, {ms['kume'].max() + 1} DBSCAN bölgesi.")


if __name__ == "__main__":
    main()
