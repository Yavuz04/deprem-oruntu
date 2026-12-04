"""Site genelinde ortak veri yükleme ve grafik yardımcıları."""
import json
import os
import threading
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import afad
from . import config as C
from .pipeline import run_pipeline

# Doğrulanmış kategorik palet (sabit sıra, döngüye girmez)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9aa4b2"     # "Diğer kümeler"
NOISE = "#d5d9df"     # gürültü noktaları
TEXT2 = "#666666"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
MAP_STYLE = os.environ.get("MAP_STYLE", "carto-positron")
MAP_CENTER = {"lat": 39.0, "lon": 35.0}


DATA_MODE = os.environ.get("DATA_MODE", "canli")          # "canli" (AFAD) veya "cevrimdisi"
UPDATE_MINUTES = int(os.environ.get("UPDATE_MINUTES", "10"))  # AFAD'a en fazla bu sıklıkla sorulur
_backfill_lock = threading.Lock()
_last_failure = {"t": 0.0, "msg": ""}


@st.cache_data(show_spinner=False, max_entries=1)
def _offline():
    if not C.CLEAN_FILE.exists():
        st.error("İşlenmiş veri bulunamadı. Proje klasöründe `python -m src.build` komutunu çalıştır.")
        st.stop()
    df = pd.read_parquet(C.CLEAN_FILE)
    ms = pd.read_parquet(C.MAINSHOCK_STATS_FILE)
    meta = json.loads(C.META_FILE.read_text(encoding="utf-8"))
    pre_mc = pd.read_parquet(C.PROCESSED_DIR / "mc_oncesi_buyuklukler.parquet")
    return df, ms, meta, pre_mc


@st.cache_data(ttl=UPDATE_MINUTES * 60, show_spinner="AFAD'dan yeni depremler kontrol ediliyor...")
def _update() -> dict:
    try:
        return afad.update(afad.LIVE_ARCHIVE)
    except afad.AfadError as e:
        return {"hata": str(e)}


@st.cache_data(show_spinner="Analizler güncel veriyle hesaplanıyor...", max_entries=2)
def _compute(version: int):
    raw, name = afad.load_catalog(afad.LIVE_ARCHIVE, gap_cache=afad.EMSC_GAP_CACHE)
    return run_pipeline(raw, name)


def _backfill_with_progress() -> bool:
    """İlk çalıştırma: AFAD arşivini kurar. Başarısızsa False döner (site yedek veriyle açılır)."""
    if time.time() - _last_failure["t"] < 600:      # 10 dk içinde tekrar deneme
        return False
    with _backfill_lock:
        if afad.archive_exists(afad.LIVE_ARCHIVE):   # başka bir oturum bu arada kurmuş olabilir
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
    """(df, ms, meta, pre_mc) döndürür. Canlı modda veriyi AFAD'dan güncel tutar."""
    if DATA_MODE == "canli":
        afad.sync_live()                             # repodaki (Actions'ın her gün güncellediği) arşivi temel al
    if DATA_MODE == "canli" and (afad.archive_exists(afad.LIVE_ARCHIVE) or _backfill_with_progress()):
        info = _update()
        version = afad.LIVE_ARCHIVE.stat().st_mtime_ns
        df, ms, meta, pre_mc = _compute(version)
        meta = dict(meta, mod="canli", durum=afad.status(), hata=info.get("hata"))
        return df, ms, meta, pre_mc
    df, ms, meta, pre_mc = _offline()
    meta = dict(meta, mod="yedek" if DATA_MODE == "canli" else "cevrimdisi", hata=_last_failure["msg"] or None)
    return df, ms, meta, pre_mc


def refresh_now():
    """'Şimdi güncelle' düğmesi: bir sonraki yüklemede AFAD'a hemen sorulur."""
    _update.clear()


def render_data_status(meta: dict):
    def tsi(s):
        if not s:
            return "–"
        t = pd.Timestamp(s)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert("Europe/Istanbul").strftime("%d.%m.%Y %H:%M")
    with st.sidebar:
        if meta.get("mod") == "canli":
            d = meta.get("durum", {})
            st.markdown(":green-badge[:material/sensors: Canlı · AFAD]")
            st.caption(f"Son kontrol: {tsi(d.get('son_guncelleme'))}  \nSon deprem: {tsi(meta['son_olay'])}  \n"
                       f"AFAD en fazla {UPDATE_MINUTES} dakikada bir sorgulanır.")
            if meta.get("hata"):
                st.caption(f":orange[Son güncelleme başarısız, önceki veri gösteriliyor.]")
            if st.button("Şimdi güncelle", icon=":material/refresh:", use_container_width=True):
                refresh_now()
                st.rerun()
        else:
            label = "Yedek veri" if meta.get("mod") == "yedek" else "Çevrimdışı mod"
            st.markdown(f":orange-badge[:material/cloud_off: {label}]")
            st.caption(f"{meta['kaynak']}  \nSon deprem: {meta['son_olay'][:10]}")
            if meta.get("mod") == "yedek":
                st.caption("AFAD'a ulaşılamadı. Site birkaç dakika sonra tekrar deneyecek.")


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#191919"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None) if legend else None,
        showlegend=legend, hoverlabel=dict(bgcolor="#ffffff", font_size=12),
        colorway=PALETTE,
    )
    if fig.layout.title.text:  # başlık ve lejant üst üste binmesin
        fig.update_layout(margin=dict(t=80), title=dict(x=0, xanchor="left", y=0.97, yanchor="top",
                                                         font=dict(size=14)))
        if legend:
            fig.update_layout(legend=dict(y=1.0, yanchor="bottom"))
    fig.update_xaxes(showgrid=False, linecolor="#c9ced6", ticks="outside", tickcolor="#c9ced6")
    fig.update_yaxes(gridcolor="#eceef1", zeroline=False, linecolor="#c9ced6")
    if fig.layout.yaxis.type == "log":  # log eksende yalnızca 10'un kuvvetleri
        fig.update_yaxes(dtick=1)
    if fig.layout.xaxis.type == "log":
        fig.update_xaxes(dtick=1)
    return fig


def map_layout(fig: go.Figure, height: int = 520, zoom: float = 4.6) -> go.Figure:
    fig.update_layout(map=dict(style=MAP_STYLE, center=MAP_CENTER, zoom=zoom),
                      height=height, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(bgcolor="rgba(255,255,255,0.85)", x=0.01, y=0.99, title=None))
    return fig


def cluster_colors(names_by_size: list[str], noise_name: str, top_n: int = 8, color_all: bool = False) -> dict:
    """En büyük top_n kümeye paletten sabit renk; diğerleri gri, gürültü açık gri."""
    colors = {}
    real = [n for n in names_by_size if n != noise_name]
    for i, n in enumerate(real):
        if color_all:
            colors[n] = PALETTE[i % len(PALETTE)]
        else:
            colors[n] = PALETTE[i] if i < top_n else OTHER
    colors[noise_name] = NOISE
    return colors


def source_note(meta: dict):
    st.caption(f"Veri: {meta['kaynak']} · {meta['ilk_olay'][:10]} – {meta['son_olay'][:10]} · "
               f"M ≥ {meta['mc']:.1f} · {meta['n_temiz']:,} deprem".replace(",", "."))
