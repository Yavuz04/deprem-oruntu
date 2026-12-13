"""GÖRÜNÜM: sayfaların ortak kullandığı küçük yardımcılar.

  - Türkçe sayı biçimi: sayi(1234.5) → "1.234,50", yuzde(0.37) → "%37"
  - Grafikler: chart() ile çizim, style() ile ortak görünüm, map_layout() ile harita
  - Sayfa parçaları: başlık, panel başlığı, sayı kartları, oran çubuğu, "Yöntem notu" kutusu

Analizle ilgisi yoktur; hesaplar analiz/ klasöründedir.
"""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analiz import ayarlar as C

from .tema import ACCENT, PALETTE, T

FONT = "Inter, Segoe UI, sans-serif"
MAP_CENTER = {"lat": 39.0, "lon": 35.25}

# Haritalara eklenen Türkçe yer adları
MAJOR_CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Kayseri", "Samsun",
                "Trabzon", "Erzurum", "Van", "Diyarbakır", "Malatya", "Kahramanmaraş", "Hatay", "Denizli", "Sivas"]
REGION_LABELS = {"Karadeniz": (42.7, 34.5), "Akdeniz": (34.9, 30.5), "Ege Denizi": (38.9, 25.4),
                 "Suriye": (35.4, 38.6), "Irak": (36.0, 43.4), "İran": (38.3, 45.6), "Gürcistan": (42.0, 43.6),
                 "Ermenistan": (40.5, 44.9), "Bulgaristan": (42.5, 26.2), "Yunanistan": (40.4, 22.5),
                 "Kıbrıs": (35.05, 33.3)}


# ================================================================ Türkçe sayı biçimi
def sayi(x, nd: int = 2) -> str:
    """Türkçe ondalık biçim: 1234.5 → '1.234,50'. Boş değer için '–'."""
    try:
        if x is None or pd.isna(x):
            return "–"
    except (TypeError, ValueError):
        pass
    s = f"{float(x):,.{nd}f}"                                       # önce İngilizce: 1,234.50
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".")   # sonra virgül ↔ nokta


def tam(n) -> str:
    """Binlik ayraçlı tam sayı: 49745 → '49.745'."""
    return sayi(n, 0)


def yuzde(x, nd: int = 0) -> str:
    """0.37 → '%37'."""
    return "%" + sayi(x * 100, nd)


def tablo(df: pd.DataFrame, nd: int | dict = 2):
    """Tabloyu Türkçe sayı biçimiyle gösterir (sıralama yine sayısal değerlerle çalışır).
    nd: tüm ondalık sütunlar için basamak sayısı ya da {sütun: basamak}."""
    num = df.select_dtypes("number").columns
    if isinstance(nd, dict):
        fmt = {c: (lambda v, k=nd.get(c, 0 if pd.api.types.is_integer_dtype(df[c]) else 2): sayi(v, k)) for c in num}
    else:
        fmt = {c: (lambda v, k=(0 if pd.api.types.is_integer_dtype(df[c]) else nd): sayi(v, k)) for c in num}
    return df.style.format(fmt)


# ================================================================ Grafikler
# Grafiklerin araç çubuğu (yakınlaştır, indir...) ve tarih/sayı biçimi Türkçe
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
    """Tüm grafikler bununla çizilir: tam genişlik + Türkçe araç çubuğu."""
    return st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key, **kwargs)


def _hover(t) -> dict:
    return dict(bgcolor=t.hover_bg, bordercolor=t.hover_border, font=dict(family=FONT, size=12, color=t.ink))


def _modebar(t) -> dict:
    return dict(bgcolor="rgba(0,0,0,0)", color=t.text2, activecolor=ACCENT)


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Grafiklerin ortak görünümü: şeffaf zemin, sade eksenler, temaya uygun renkler."""
    t = T()
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family=FONT, size=13, color=t.text),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None) if legend else None,
        showlegend=legend, hoverlabel=_hover(t), modebar=_modebar(t),
        colorway=PALETTE, separators=",.",          # Türkçe: ondalık virgül, binlik nokta
        barcornerradius=4,                           # çubukların ucu yuvarlak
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
    """Haritaya Türkçe yer adları: ülke ölçeğinde büyük şehirler, yakınlaştırılmış haritada 81 il merkezi."""
    cities = [(n, C.CITIES[n]) for n in MAJOR_CITIES] if zoom < 5.5 else list(C.IL_MERKEZLERI.items())
    layer = lambda pts, size, color: go.Scattermap(
        lat=[p[1][0] for p in pts], lon=[p[1][1] for p in pts], text=[p[0] for p in pts], mode="text",
        textfont=dict(size=size, color=color), hoverinfo="skip", showlegend=False, name="Yer adları")
    t = T()
    return [layer(cities, 11, t.city),
            layer(list(REGION_LABELS.items()), 12, t.region)]


def map_layout(fig: go.Figure, height: int = 520, zoom: float = 4.3, labels: bool = True) -> go.Figure:
    """Haritaların ortak görünümü: altlık, Türkiye merkezli görünüm, Türkçe yer adları."""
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
    """Küme renkleri: en büyük 8 küme paletten renk alır, diğerleri gri, gürültü soluk gri.
    color_all=True (K-Means): tüm kümeler renkli, 8 renk tekrar eder."""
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


# ================================================================ Sayfa parçaları
def _kaynak_ogeleri(meta: dict) -> list[tuple[str, str]]:
    d = lambda s: pd.Timestamp(s[:10]).strftime("%d.%m.%Y")
    return [("Veri", meta["kaynak"]), ("Dönem", f"{d(meta['ilk_olay'])} – {d(meta['son_olay'])}"),
            ("Eşik", f"M ≥ {sayi(meta['mc'], 1)}"), ("Kayıt", f"{tam(meta['n_temiz'])} deprem")]


def source_note(meta: dict):
    """Veri kaynağını sayfa sonunda küçük bir not olarak gösterir."""
    st.html('<p class="dz-note">' + " · ".join(f"{k}: {html.escape(str(v))}" for k, v in _kaynak_ogeleri(meta))
            + "</p>")


def buyuk_harf(s: str) -> str:
    """Türkçe büyük harf: i → İ, ı → I (Python'un str.upper()'ı i'yi I yapar)."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def page_header(title: str, eyebrow: str, meta: dict | None = None):
    """Sayfa başlığı: üstte küçük bölüm etiketi, başlık ve (meta verilirse) veri kaynağı etiketleri."""
    chips = ""
    if meta:
        chips = '<div class="dz-chips">' + "".join(
            f'<span class="dz-chip">{k} <b>{html.escape(str(v))}</b></span>' for k, v in _kaynak_ogeleri(meta)
        ) + "</div>"
    st.html(f'<p class="dz-eyebrow">{html.escape(buyuk_harf(eyebrow))}</p>'
            f'<h1 class="dz-title">{html.escape(title)}</h1>{chips}')


def panel_title(title: str, sub: str | None = None):
    """Panelin başlık satırı (yanında küçük nokta simgesi, altında açıklama)."""
    sub_html = f'<p class="dz-panel-sub">{html.escape(sub)}</p>' if sub else ""
    st.html(f'<div class="dz-panel-title"><span class="dz-dot"></span><div><h3>{html.escape(title)}</h3>'
            f'{sub_html}</div></div>')


def stat_strip(items: list[tuple[str, str]]):
    """Haritanın alt kenarındaki bilgi şeridi. items: [(etiket, değer), ...]"""
    cells = "".join(f"<div><span>{html.escape(k)}</span><strong>{html.escape(v)}</strong></div>" for k, v in items)
    st.html(f'<div class="dz-strip">{cells}</div>')


def kpi_cards(items: list[tuple[str, str, str]], yatay: bool = False):
    """İkonlu büyük sayı kartları. items: [(ikon adı, etiket, değer), ...]; yatay=True: yan yana."""
    cards = "".join(f'<div class="dz-kpi"><span class="dz-ico">{i}</span><div><span>{html.escape(k)}</span>'
                    f'<strong class="dz-num">{html.escape(v)}</strong></div></div>' for i, k, v in items)
    st.html(f'<div class="dz-kpis{" yatay" if yatay else ""}">{cards}</div>')


def segment_bar(label: str, parts: list[tuple[str, int, str]], total_text: str):
    """Parçalı oran çubuğu + açıklama listesi. parts: [(ad, sayı, renk), ...]"""
    def on(hex_color: str) -> str:
        """Parça üstündeki yazının rengi: zemin açıksa koyu, koyuysa beyaz (okunabilirlik)."""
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


def ders_notu(baslik: str, govde: str | None = None, expanded: bool = False):
    """Kullanılan yöntemi anlatan katlanır "Yöntem notu" kutusu. govde verilmezse kutu döner, içine yazılır."""
    box = st.expander(f":material/menu_book: Yöntem notu: {baslik}", expanded=expanded)
    if govde:
        box.markdown(govde)
    return box
