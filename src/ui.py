"""Site genelinde ortak veri yükleme, tasarım sistemi ve grafik yardımcıları."""
import html
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import afad
from . import config as C
from .pipeline import run_pipeline

# ---------------------------------------------------------------- Tasarım sistemi
# Değerler .streamlit/config.toml ve src/style.css / style-light.css ile aynı.
# Kategorik palet hem koyu (#15171d) hem açık (#ffffff) zeminde doğrulandı: komşu renkler renk körlüğü
# (CVD ΔE ≥ 11) ve normal görüş (ΔE ≥ 17) testlerini geçiyor. Sıra sabit, döngüye girmez; 9. küme "Diğer" olur.
# Renk varlığa bağlı kalsın diye iki temada da aynı palet kullanılıyor.
PALETTE = ["#e5489c", "#e76624", "#00a888", "#d28e05", "#338ced", "#0aac23", "#9887ef", "#eb6263"]
# Olay türleri haritada (tüm çiftler yan yana gelebilir) de ayırt edilsin diye ayrı doğrulanmış üçlü
EVENT_COLORS = {"Ana şok": "#e5489c", "Artçı": "#338ced", "Öncü": "#d28e05"}
EVENT_ORDER = ["Ana şok", "Artçı", "Öncü"]
ACCENT = "#e5489c"
MAP_CENTER = {"lat": 39.0, "lon": 35.25}
_CSS = Path(__file__).with_name("style.css")
_CSS_LIGHT = Path(__file__).with_name("style-light.css")

# Temaya bağlı renkler. "seq" skalası iki temada da "az → çok" sırasında: az olan zemine
# yakın (geri planda), çok olan zemine en zıt renk. Böylece kullanan kod temadan bağımsız kalır.
# Etiketsiz harita altlığı: hazır altlıkların ülke adları İngilizce; yer adlarını Türkçe biz ekliyoruz.
TEMALAR = {
    "koyu": dict(
        ad="koyu", ink="#eceef3", text="#c9ced8", text2="#a3a9b6", surface="#111318",
        grid="rgba(255,255,255,0.06)", axis="rgba(255,255,255,0.14)",
        other="#5b6272", noise="#363b46",                   # "Diğer kümeler" ve gürültü noktaları
        map_style="carto-darkmatter-nolabels", city="#b4bac6", region="#5f6675",
        legend_bg="rgba(14,16,21,0.78)", line="rgba(255,255,255,0.08)",
        hover_bg="#1b1e26", hover_border="rgba(255,255,255,0.14)",
        seq=["#2a1424", "#4a1a3c", "#71205a", "#9c2a7a", "#c83a91", "#e5489c", "#ef7cb8", "#f6b0d5"],
        ring="236,238,243", halo="#0b0d12", logo="assets/logo.svg",
    ),
    "acik": dict(
        ad="acik", ink="#1d2029", text="#3f4550", text2="#5b6270", surface="#ffffff",
        grid="rgba(15,17,22,0.07)", axis="rgba(15,17,22,0.18)",
        other="#9aa4b2", noise="#d5d9df",
        map_style="carto-positron-nolabels", city="#3f4550", region="#8b95a3",
        legend_bg="rgba(255,255,255,0.88)", line="rgba(15,17,22,0.08)",
        hover_bg="#ffffff", hover_border="rgba(15,17,22,0.12)",
        seq=["#fbe6f1", "#f7c7e0", "#f09fca", "#e66fae", "#d9469a", "#c42f82", "#9c2a7a", "#71205a"],
        ring="196,47,130", halo="#ffffff", logo="assets/logo-light.svg",
    ),
}
def tema_adi() -> str:
    """Bu oturumun teması: Streamlit'in tarayıcıda o an uyguladığı tema (ilk çalışmadan itibaren biliniyor).
    Sayfanın CSS'i ve grafikleri buna bağlı olduğu için Streamlit'in kendi bileşenleriyle hiç ayrışmaz.
    İlk ziyarette cihazın ayarı, sonrasında Görünüm düğmesiyle seçilen tema."""
    return "acik" if st.context.theme.type == "light" else "koyu"


class _Tema(dict):
    __getattr__ = dict.__getitem__


def T() -> _Tema:
    """Geçerli temanın renkleri: T().ink, T().seq ... (oturuma özel; iki ziyaretçi birbirini etkilemez)."""
    t = _Tema(TEMALAR[tema_adi()])
    if os.environ.get("MAP_STYLE"):
        t["map_style"] = os.environ["MAP_STYLE"]
    return t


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
            st.html('<span class="dz-status live"><i></i>Canlı · AFAD</span>')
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
            st.html(f'<span class="dz-status off"><i></i>{label}</span>')
            st.caption(f"{meta['kaynak']}  \nSon deprem: {meta['son_olay'][:10]}")
            if meta.get("mod") == "yedek":
                st.caption("AFAD'a ulaşılamadı. Site birkaç dakika sonra tekrar deneyecek.")


FONT = "Inter, Segoe UI, sans-serif"


def _hover(t) -> dict:
    return dict(bgcolor=t.hover_bg, bordercolor=t.hover_border, font=dict(family=FONT, size=12, color=t.ink))


def _modebar(t) -> dict:
    return dict(bgcolor="rgba(0,0,0,0)", color=t.text2, activecolor=ACCENT)


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Grafiklerin ortak görünümü: şeffaf zemin (cam panelin üstünde durur), sessiz eksen ve kılavuzlar."""
    t = T()
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family=FONT, size=13, color=t.text),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None) if legend else None,
        showlegend=legend, hoverlabel=_hover(t), modebar=_modebar(t),
        colorway=PALETTE, separators=",.",          # Türkçe: ondalık virgül, binlik nokta
        barcornerradius=4,                           # çubukların veri ucu yuvarlak, taban düz
    )
    fig.update_coloraxes(colorbar=dict(outlinewidth=0, thickness=12, tickfont=dict(color=t.text2)))
    if fig.layout.title.text:  # başlık ve lejant üst üste binmesin
        fig.update_layout(margin=dict(t=80), title=dict(x=0, xanchor="left", y=0.97, yanchor="top",
                                                         font=dict(size=14, color=t.ink)))
        if legend:
            fig.update_layout(legend=dict(y=1.0, yanchor="bottom"))
    fig.update_xaxes(showgrid=False, linecolor=t.axis, ticks="outside", tickcolor=t.axis, zeroline=False)
    fig.update_yaxes(gridcolor=t.grid, zeroline=False, linecolor=t.axis)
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
    t = T()
    return [layer([(n, C.CITIES[n]) for n in names], 11, t.city),
            layer(list(REGION_LABELS.items()), 12, t.region)]


def map_layout(fig: go.Figure, height: int = 520, zoom: float = 4.3, labels: bool = True) -> go.Figure:
    t = T()
    if labels:
        fig.add_traces(_place_labels(zoom))
    fig.update_layout(map=dict(style=t.map_style, center=MAP_CENTER, zoom=zoom),
                      height=height, margin=dict(l=0, r=0, t=0, b=0), separators=",.",
                      paper_bgcolor=t.surface, font=dict(family=FONT, color=t.text),
                      hoverlabel=_hover(t), modebar=_modebar(t),
                      legend=dict(bgcolor=t.legend_bg, bordercolor=t.line,
                                  borderwidth=1, font=dict(color=t.ink), x=0.01, y=0.99, title=None))
    fig.update_coloraxes(colorbar=dict(outlinewidth=0, thickness=12, bgcolor=t.legend_bg,
                                       tickfont=dict(color=t.text2), title_font_color=t.ink))
    return fig


def cluster_colors(names_by_size: list[str], noise_name: str, top_n: int = 8, color_all: bool = False) -> dict:
    """En büyük top_n kümeye paletten sabit renk; diğerleri gri, gürültü zemine yakın gri."""
    t = T()
    colors = {}
    real = [n for n in names_by_size if n != noise_name]
    for i, n in enumerate(real):
        if color_all:
            colors[n] = PALETTE[i % len(PALETTE)]
        else:
            colors[n] = PALETTE[i] if i < top_n else t.other
    colors[noise_name] = t.noise
    return colors


def _chips(meta: dict) -> str:
    d = lambda s: pd.Timestamp(s[:10]).strftime("%d.%m.%Y")
    items = [("Veri", meta["kaynak"]), ("Dönem", f"{d(meta['ilk_olay'])} – {d(meta['son_olay'])}"),
             ("Eşik", f"M ≥ {sayi(meta['mc'], 1)}"), ("Kayıt", f"{tam(meta['n_temiz'])} deprem")]
    return "".join(f'<span class="dz-chip">{k} <b>{html.escape(str(v))}</b></span>' for k, v in items)


def source_note(meta: dict):
    st.html(f'<div class="dz-chips">{_chips(meta)}</div>')


# ---------------------------------------------------------------- Arayüz bileşenleri
def inject_css():
    """Tasarım sisteminin CSS'ini sayfaya ekler (app.py her çalışmada bir kez çağırır).
    Açık temada style-light.css yalnızca renk değişkenlerini ezer."""
    css = _CSS.read_text(encoding="utf-8")
    if tema_adi() == "acik":
        css += _CSS_LIGHT.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


# Uygulamanın sayfa yolları (app.py'deki st.Page dosya adları; ana sayfa "")
_SAYFALAR = ["", "canli", "veri_on_isleme", "kumeleme", "artci", "kurallar", "bulgular"]

# Streamlit kendi bileşenlerinin temasını (kaydırıcı, tablo...) tarayıcıda "stActiveTheme-<yol>-v2" anahtarında
# tutar ve bunu koddan değiştirmenin resmi bir yolu yok. Geçiş şöyle: seçim bu anahtara (her sayfa yolu için)
# yazılır, ekran hedef temanın zemin rengiyle kısa bir solmayla örtülür ve sayfa yeniden açılır. Yeni açılışta
# Streamlit hedef temayla başlar; CSS ve grafikler de tema_adi() üzerinden ona uyar. Geçiş sırasında sayfa
# eski temada kalır, iki tema hiçbir an karışmaz. Anahtar biçimi requirements.txt'te sabitlenen Streamlit 1.68'e göre;
# tarayıcı yazmayı engellerse sayfa eski temayla açılır (bozuk bir ara hâl oluşmaz).
_TEMA_JS = """<script>(() => {
  const want = %(want)s, bg = %(bg)s, pages = %(pages)s;   /* istek no: %(nonce)s */
  try {
    let base = location.pathname;
    for (const p of pages) if (p && base.endsWith("/" + p)) { base = base.slice(0, -p.length); break; }
    if (!base.endsWith("/")) base += "/";
    for (const p of pages) localStorage.setItem(`stActiveTheme-${base + p}-v2`, JSON.stringify(want));
    localStorage.setItem(`stActiveTheme-${location.pathname}-v2`, JSON.stringify(want));
  } catch (e) {}
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const veil = document.createElement("div");
  veil.style.cssText = "position:fixed;inset:0;z-index:2147483647;pointer-events:none;opacity:0;background:" + bg
    + (still ? "" : ";transition:opacity 160ms cubic-bezier(0.23,1,0.32,1)");
  document.body.appendChild(veil);
  requestAnimationFrame(() => requestAnimationFrame(() => { veil.style.opacity = "1"; }));
  setTimeout(() => location.reload(), still ? 0 : 170);
})();</script>"""


def _tema_istendi():
    st.session_state["dz_tema_istek"] = st.session_state["dz_tema_secim"]


def tema_secici():
    """Kenar çubuğundaki Koyu / Açık düğmesi. Seçim değişince sayfa hedef temada yeniden açılır."""
    ad = tema_adi()
    st.session_state.setdefault("dz_tema_secim", ad)
    st.segmented_control("Görünüm", ["koyu", "acik"], key="dz_tema_secim", required=True,
                         format_func=lambda k: ":material/dark_mode: Koyu" if k == "koyu"
                         else ":material/light_mode: Açık", on_change=_tema_istendi, width="stretch")
    istek = st.session_state.pop("dz_tema_istek", None)
    if istek and istek != ad:
        st.html(_TEMA_JS % dict(want=json.dumps("Light" if istek == "acik" else "Dark"),
                                bg=json.dumps("#f4f5f8" if istek == "acik" else "#0b0d12"),
                                pages=json.dumps(_SAYFALAR), nonce=time.time_ns()),
                unsafe_allow_javascript=True)


def buyuk_harf(s: str) -> str:
    """Türkçe kurala göre büyük harf: i → İ, ı → I. (CSS text-transform ve Python'un str.upper()'ı i'yi I yapar.)"""
    return s.replace("i", "İ").replace("ı", "I").upper()


def page_header(title: str, eyebrow: str, meta: dict | None = None):
    """Sayfa başlığı: üstte küçük bölüm etiketi (büyük harfle), başlık ve veri kaynağı çipleri."""
    chips = f'<div class="dz-chips">{_chips(meta)}</div>' if meta else ""
    st.html(f'<p class="dz-eyebrow">{html.escape(buyuk_harf(eyebrow))}</p>'
            f'<h1 class="dz-title">{html.escape(title)}</h1>{chips}')


def panel_title(title: str, sub: str | None = None):
    """Cam panelin başlık satırı (referanstaki ◉ simgeli başlık)."""
    sub_html = f'<p class="dz-panel-sub">{html.escape(sub)}</p>' if sub else ""
    st.html(f'<div class="dz-panel-title"><span class="dz-dot"></span><div><h3>{html.escape(title)}</h3>'
            f'{sub_html}</div></div>')


def stat_strip(items: list[tuple[str, str]]):
    """Haritanın alt kenarına binen yarı saydam bilgi şeridi. items: (etiket, değer)."""
    cells = "".join(f"<div><span>{html.escape(k)}</span><strong>{html.escape(v)}</strong></div>" for k, v in items)
    st.html(f'<div class="dz-strip">{cells}</div>')


def kpi_cards(items: list[tuple[str, str, str]]):
    """İkonlu büyük sayı kartları. items: (material ikon adı, etiket, değer)."""
    cards = "".join(f'<div class="dz-kpi"><span class="dz-ico">{i}</span><div><span>{html.escape(k)}</span>'
                    f'<strong class="dz-num">{html.escape(v)}</strong></div></div>' for i, k, v in items)
    st.html(f'<div class="dz-kpis">{cards}</div>')


def segment_bar(label: str, parts: list[tuple[str, int, str]], total_text: str):
    """Parçalı oran çubuğu + lejant. parts: (ad, sayı, renk). Etiket rengi metin rengidir, seri rengi değil."""
    def on(hex_color: str) -> str:
        """Segment üstündeki yazı: WCAG göreli parlaklığa göre koyu ya da açık (sarı üstünde beyaz okunmaz)."""
        r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        lin = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
        lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        return "#0b0d12" if (lum + 0.05) / 0.05 > 1.05 / (lum + 0.05) else "#ffffff"

    total = sum(n for _, n, _ in parts) or 1
    segs = "".join(f'<div style="flex:{n} 1 0;background:{c};color:{on(c)}">'
                   f'{yuzde(n / total) if n / total >= 0.08 else ""}</div>' for _, n, c in parts)
    legend = "".join(f'<li><i style="background:{c}"></i>{html.escape(a)}<b>{tam(n)} · {yuzde(n / total)}</b></li>'
                     for a, n, c in parts)
    st.html(f'<p class="dz-label">{html.escape(label)}</p><p class="dz-big dz-num">{html.escape(total_text)}</p>'
            f'<div class="dz-seg" role="img" aria-label="{html.escape(label)}">{segs}</div>'
            f'<ul class="dz-legend">{legend}</ul>')


def icon_rows(label: str, rows: list[tuple[str, str, str]]):
    """İkon + değer + açıklama satırları. rows: (material ikon adı, değer, açıklama)."""
    body = "".join(f'<div class="dz-row"><span class="dz-ico">{i}</span><div><strong>{html.escape(v)}</strong>'
                   f'<span>{html.escape(t)}</span></div></div>' for i, v, t in rows)
    st.html(f'<p class="dz-label">{html.escape(label)}</p><div class="dz-rows">{body}</div>')


def ders_notu(baslik: str, govde: str | None = None, expanded: bool = False):
    """Kullanılan yöntemi anlatan katlanır kutu. govde verilmezse içine yazılmak üzere döndürülür."""
    box = st.expander(f":material/menu_book: Yöntem notu: {baslik}", expanded=expanded)
    if govde:
        box.markdown(govde)
    return box
