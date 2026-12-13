"""VERİ YÜKLEME: sitenin bütün sayfaları veriyi load_all() ile alır.

İki mod var:
  canlı (varsayılan)  AFAD arşivi güncellenir, analiz zinciri (analiz/hesapla.py) güncel veriyle çalıştırılır.
  yedek / çevrimdışı  AFAD'a ulaşılamazsa ya da DATA_MODE=cevrimdisi ise data/processed/ içindeki
                      hazır sonuçlar okunur.

Önbellek (st.cache_data): analiz yalnızca veri değiştiğinde yeniden hesaplanır; her sayfa açılışında değil.
"""
import json
import os
import threading
import time

import pandas as pd
import streamlit as st

from analiz import ayarlar as C
from analiz.hesapla import run_pipeline
from veri_kaynaklari import afad

DATA_MODE = os.environ.get("DATA_MODE", "canli")              # "canli" (AFAD) veya "cevrimdisi"
UPDATE_MINUTES = int(os.environ.get("UPDATE_MINUTES", "10"))  # AFAD'a en fazla bu sıklıkla sorulur
_backfill_lock = threading.Lock()
_last_failure = {"t": 0.0, "msg": ""}


@st.cache_data(show_spinner=False, max_entries=1)
def _offline():
    """Yedek veri: data/processed/ içindeki hazır sonuçlar."""
    if not C.CLEAN_FILE.exists():
        st.error("İşlenmiş veri bulunamadı. Proje klasöründe `python -m analiz.hesapla` komutunu çalıştır.")
        st.stop()
    df = pd.read_parquet(C.CLEAN_FILE)
    ms = pd.read_parquet(C.MAINSHOCK_STATS_FILE)
    meta = json.loads(C.META_FILE.read_text(encoding="utf-8"))
    pre_mc = pd.read_parquet(C.PRE_MC_FILE)
    return df, ms, meta, pre_mc


@st.cache_data(ttl=UPDATE_MINUTES * 60, show_spinner="AFAD'dan yeni depremler kontrol ediliyor...")
def _update() -> dict:
    """AFAD'a yeni deprem var mı diye sorar. ttl sayesinde en fazla 10 dakikada bir çalışır."""
    try:
        return afad.update(afad.LIVE_ARCHIVE)
    except afad.AfadError as e:
        return {"hata": str(e)}


@st.cache_data(show_spinner="Analizler güncel veriyle hesaplanıyor...", max_entries=2)
def _compute(version: int):
    """Tüm analiz zinciri. version = arşiv dosyasının değişme zamanı: arşiv değişmedikçe önbellekten gelir."""
    raw, name = afad.load_catalog(afad.LIVE_ARCHIVE, gap_cache=afad.EMSC_GAP_CACHE)
    return run_pipeline(raw, name)


def _backfill_with_progress() -> bool:
    """Arşiv hiç yoksa (ilk çalıştırma) AFAD'dan kurar. Başarısızsa False (site yedek veriyle açılır)."""
    if time.time() - _last_failure["t"] < 600:      # son 10 dakikada başarısız olduysa tekrar deneme
        return False
    with _backfill_lock:
        if afad.archive_exists(afad.LIVE_ARCHIVE):   # başka bir ziyaretçi bu arada kurmuş olabilir
            return True
        box = st.status("AFAD deprem arşivi ilk kez kuruluyor (1990'dan bugüne). Bu işlem bir kez yapılır, "
                        "birkaç dakika sürebilir...", expanded=True)
        bar = box.progress(0.0)
        try:
            afad.backfill(lambda p, m: bar.progress(min(p, 1.0), text=m), path=afad.LIVE_ARCHIVE)
            box.update(label="AFAD arşivi kuruldu", state="complete", expanded=False)
            return True
        except afad.AfadError as e:
            _last_failure.update(t=time.time(), msg=str(e))
            box.update(label="AFAD'a ulaşılamadı, projeyle gelen yedek veri kullanılıyor", state="error",
                       expanded=False)
            return False


def load_all():
    """★ Sayfaların veri kaynağı. Döner: (df, ms, meta, pre_mc)

    df      temiz katalog (tüm depremler, olay türüyle)
    ms      ana şok tablosu (deprem bölgesiyle)
    meta    özet bilgiler + veri modu ("canli" / "yedek" / "cevrimdisi")
    pre_mc  Mc filtresinden önceki büyüklükler
    """
    if DATA_MODE == "canli":
        afad.sync_live()                             # repodaki (her gün güncellenen) arşivi temel al
    if DATA_MODE == "canli" and (afad.archive_exists(afad.LIVE_ARCHIVE) or _backfill_with_progress()):
        info = _update()                             # 1. AFAD'dan yeni depremleri al
        version = afad.LIVE_ARCHIVE.stat().st_mtime_ns
        df, ms, meta, pre_mc = _compute(version)     # 2. analizleri (gerekirse) yeniden hesapla
        meta = dict(meta, mod="canli", durum=afad.status(), hata=info.get("hata"))
        return df, ms, meta, pre_mc
    df, ms, meta, pre_mc = _offline()                # AFAD yoksa hazır sonuçlar
    meta = dict(meta, mod="yedek" if DATA_MODE == "canli" else "cevrimdisi", hata=_last_failure["msg"] or None)
    return df, ms, meta, pre_mc


def refresh_now():
    """'Şimdi güncelle' düğmesi: önbelleği siler, bir sonraki yüklemede AFAD'a hemen sorulur."""
    _update.clear()


def render_data_status(meta: dict):
    """Kenar çubuğundaki veri durumu: Canlı · AFAD / Yedek veri, son kontrol zamanı, güncelle düğmesi."""
    def tsi(s):
        if not s:
            return "–"
        t = pd.Timestamp(s)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert("Europe/Istanbul").strftime("%d.%m.%Y %H:%M")
    with st.sidebar:
        if meta.get("mod") == "canli":
            d = meta.get("durum", {})
            st.html('<span class="dz-status live"><i></i>Canlı · AFAD</span>')
            st.caption(f"Son kontrol: {tsi(d.get('son_guncelleme'))}  \nSon deprem: {tsi(meta['son_olay'])}  \n"
                       f"AFAD en fazla {UPDATE_MINUTES} dakikada bir sorgulanır.")
            if meta.get("hata"):
                st.caption(":orange[Son güncelleme başarısız, önceki veri gösteriliyor.]")
            if st.button("Şimdi güncelle", icon=":material/refresh:", width="stretch",
                         help="AFAD'a 10 dakikalık süreyi beklemeden hemen sor."):
                refresh_now()
                st.rerun()
        else:
            label = "Yedek veri" if meta.get("mod") == "yedek" else "Çevrimdışı mod"
            st.html(f'<span class="dz-status off"><i></i>{label}</span>')
            st.caption(f"{meta['kaynak']}  \nSon deprem: {meta['son_olay'][:10]}")
            if meta.get("mod") == "yedek":
                st.caption("AFAD'a ulaşılamadı. Site birkaç dakika sonra tekrar deneyecek.")
