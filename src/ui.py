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
# Etiketsiz altlık: hazır altlıkların ülke adları İngilizce ("TURKEY", "SYRIA"). Yer adlarını aşağıda Türkçe ekliyoruz.
MAP_STYLE = os.environ.get("MAP_STYLE", "carto-positron-nolabels")
MAP_CENTER = {"lat": 39.0, "lon": 35.25}

# Haritalara eklenen Türkçe yer adları
MAJOR_CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Kayseri", "Samsun",
                "Trabzon", "Erzurum", "Van", "Diyarbakır", "Malatya", "Kahramanmaraş", "Hatay", "Denizli", "Sivas"]
REGION_LABELS = {"Karadeniz": (42.7, 34.5), "Akdeniz": (34.9, 30.5), "Ege Denizi": (38.9, 25.4),
                 "Suriye": (35.4, 38.6), "Irak": (36.0, 43.4), "İran": (38.3, 45.6), "Gürcistan": (42.0, 43.6),
                 "Ermenistan": (40.5, 44.9), "Bulgaristan": (42.5, 26.2), "Yunanistan": (40.4, 22.5),
                 "Kıbrıs": (35.05, 33.3)}


# ---------------------------------------------------------------- Türkçe sayı biçimi
def sayi(x, nd: int = 2) -> str:
    """Türkçe ondalık biçim: 1234.5 -> '1.234,50'. NaN için '–'."""
    try:
        if x is None or pd.isna(x):
            return "–"
    except (TypeError, ValueError):
        pass
    s = f"{float(x):,.{nd}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")


def tam(n) -> str:
    """Binlik ayraçlı tam sayı: 49745 -> '49.745'."""
    return sayi(n, 0)


def yuzde(x, nd: int = 0) -> str:
    """0.37 -> '%37'."""
    return "%" + sayi(x * 100, nd)


def tablo(df: pd.DataFrame, nd: int | dict = 2):
    """Tabloyu Türkçe sayı biçimiyle gösterir (sıralama sayısal değerlerle çalışmaya devam eder).
    nd: tüm ondalık sütunlar için basamak sayısı ya da {sütun: basamak}."""
    num = df.select_dtypes("number").columns
    if isinstance(nd, dict):
        fmt = {c: (lambda v, k=nd.get(c, 0 if pd.api.types.is_integer_dtype(df[c]) else 2): sayi(v, k)) for c in num}
    else:
        fmt = {c: (lambda v, k=(0 if pd.api.types.is_integer_dtype(df[c]) else nd): sayi(v, k)) for c in num}
    return df.style.format(fmt)


# ---------------------------------------------------------------- Grafik araç çubuğu (Türkçe)
_TR_LOCALE = {
    "dictionary": {
        "Autoscale": "Otomatik ölçekle", "Box Select": "Kutu ile seç", "Lasso Select": "Serbest seç",
        "Compare data on hover": "Üzerine gelince karşılaştır", "Show closest data on hover": "En yakın veriyi göster",
        "Double-click on legend to isolate one trace": "Tek seriyi görmek için açıklamaya çift tıklayın",
        "Double-click to zoom back out": "Uzaklaşmak için çift tıklayın",
        "Download plot": "Grafiği indir", "Download plot as a png": "PNG olarak indir",
        "Pan": "Kaydır", "Produced with Plotly.js": "Plotly.js ile üretildi", "Reset": "Sıfırla",
        "Reset axes": "Eksenleri sıfırla", "Reset view": "Görünümü sıfırla", "Reset views": "Görünümleri sıfırla",
        "Toggle Spike Lines": "Kılavuz çizgilerini aç/kapa", "Zoom": "Yakınlaştır (alan seç)",
        "Zoom in": "Yakınlaştır", "Zoom out": "Uzaklaştır", "Snapshot succeeded": "Görüntü alındı",
        "Taking snapshot - this may take a few seconds": "Görüntü alınıyor, birkaç saniye sürebilir",
        "lat:": "enlem:", "lon:": "boylam:", "trace": "seri",
    },
    "format": {
        "days": ["Pazar", "Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi"],
        "shortDays": ["Paz", "Pzt", "Sal", "Çar", "Per", "Cum", "Cmt"],
        "months": ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül",
                   "Ekim", "Kasım", "Aralık"],
        "shortMonths": ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"],
        "date": "%d.%m.%Y", "decimal": ",", "thousands": ".",
    },
}
PLOTLY_CONFIG = {
    "locale": "tr", "locales": {"tr": _TR_LOCALE},
    "displaylogo": False,
    # Seçim araçları bu sitede bir işe yaramıyor; kalabalık yapmasın
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "toggleSpikelines", "hoverClosestCartesian",
                               "hoverCompareCartesian"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def chart(fig, key: str | None = None, **kwargs):
    """Tüm grafikler bununla çizilir: tam genişlik + Türkçe araç çubuğu ve sayı biçimi."""
    return st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key, **kwargs)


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
            if st.button("Şimdi güncelle", icon=":material/refresh:", width="stretch",
                         help="AFAD'a 10 dakikalık süreyi beklemeden hemen sor."):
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
        colorway=PALETTE, separators=",.",          # Türkçe: ondalık virgül, binlik nokta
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


def _place_labels(zoom: float) -> list[go.Scattermap]:
    """Türkçe yer adları. Ülke ölçeğinde büyük şehirler, yakınlaştırılmış haritada tüm il merkezleri.
    (Harita yazılarında boyut/renk nokta başına verilemediği için şehirler ve bölgeler ayrı katman.)"""
    if zoom < 5.5:
        names = MAJOR_CITIES
    else:   # config.CITIES'in ilk bölümü il merkezleri, "Ege Denizi (Midilli)" gibi bölge adları hariç
        names = [n for n in C.CITIES if "(" not in n and n not in REGION_LABELS and n not in
                 ("Girit", "Kuzey Ege", "Doğu Akdeniz")]
    layer = lambda pts, size, color: go.Scattermap(
        lat=[p[1][0] for p in pts], lon=[p[1][1] for p in pts], text=[p[0] for p in pts], mode="text",
        textfont=dict(size=size, color=color), hoverinfo="skip", showlegend=False, name="Yer adları")
    return [layer([(n, C.CITIES[n]) for n in names], 11, "#4a4f57"),
            layer(list(REGION_LABELS.items()), 12, "#8b95a3")]


def map_layout(fig: go.Figure, height: int = 520, zoom: float = 4.3, labels: bool = True) -> go.Figure:
    if labels:
        fig.add_traces(_place_labels(zoom))
    fig.update_layout(map=dict(style=MAP_STYLE, center=MAP_CENTER, zoom=zoom),
                      height=height, margin=dict(l=0, r=0, t=0, b=0), separators=",.",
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
    d = lambda s: pd.Timestamp(s[:10]).strftime("%d.%m.%Y")
    st.caption(f"Veri: {meta['kaynak']} · {d(meta['ilk_olay'])} – {d(meta['son_olay'])} · "
               f"M ≥ {sayi(meta['mc'], 1)} · {tam(meta['n_temiz'])} deprem")


def ders_notu(baslik: str, govde: str | None = None, expanded: bool = False):
    """Kullanılan yöntemi anlatan katlanır kutu. govde verilmezse içine yazılmak üzere döndürülür."""
    box = st.expander(f":material/menu_book: Yöntem notu: {baslik}", expanded=expanded)
    if govde:
        box.markdown(govde)
    return box
