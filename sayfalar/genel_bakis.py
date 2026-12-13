"""GENEL BAKIŞ: katalogun özeti (M4+ depremler haritası, yıllara göre deprem sayısı, olay türü oranları).

Hesap yok; temiz katalog (df) ve olay türü sayıları doğrudan gösterilir.
"""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analiz.ayarlar import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN
from analiz.cografya import nearest_place
from arayuz.gorunum import (chart, kpi_cards, map_layout, page_header, panel_title, sayi, segment_bar, source_note,
                            stat_strip, style, tam, yuzde)
from arayuz.tema import EVENT_COLORS, EVENT_ORDER, T
from arayuz.veri_yukleme import load_all


df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)
MAP_MIN_M = 4.0        # haritada gösterilen en küçük büyüklük (tüm katalog binlerce üst üste nokta olurdu)
EDGE_FADE_DEG = 2.0    # katalog sınırına bu kadar dereceden yakın noktalar kenara doğru saydamlaşır

page_header("Türkiye Deprem Verisinden Örüntü Madenciliği", "Genel bakış")
st.markdown(
    "Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde **üç tür örüntü** aranıyor: "
    "depremlerin **mekânda** nasıl kümelendiği (DBSCAN, K-Means), büyük depremlerin **zamanda** nasıl artçı "
    "dizileri ürettiği (Gardner-Knopoff) ve deprem özellikleri arasındaki **birliktelikler** (FP-Growth)."
)

counts = meta["olay_turu_sayilari"]
n_main, n_after, n_fore = (counts.get(k, 0) for k in EVENT_ORDER)
big = df[df["magnitude"] >= 6]
top = df.loc[df["magnitude"].idxmax()]
top_t = top["time_utc"].tz_convert("Europe/Istanbul")

left, right = st.columns([2.15, 1], gap="medium")
with left:
    # ---- Harita paneli: en büyük deprem halkalarla işaretli, alt kenarda bilgi şeridi
    with st.container(key="glass_map"):
        panel_title(f"M ≥ {sayi(MAP_MIN_M, 0)} depremler",
                    "Renk deprem türünü, nokta boyutu büyüklüğü gösterir. Halkalar katalogdaki en büyük deprem.")
        m = df.loc[df["magnitude"] >= MAP_MIN_M, ["time_utc", "latitude", "longitude", "magnitude", "depth_km",
                                                  "olay_turu"]].copy()
        m["tarih"] = m["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
        # Katalog düz bir kutu (enlem 35–43°, boylam 25–45,5°): noktalar kutunun kenarında birden bitince
        # Türkiye'nin çevresi dikdörtgen gibi görünüyordu. Kenara yaklaştıkça noktalar saydamlaşıyor; böylece
        # sınır keskin bir çizgi değil, yumuşak bir geçiş oluyor. Analizler kutunun tamamını kullanmaya devam ediyor.
        edge = np.minimum.reduce([m["latitude"] - LAT_MIN, LAT_MAX - m["latitude"],
                                  m["longitude"] - LON_MIN, LON_MAX - m["longitude"]])
        m["alpha"] = 0.95 * np.clip(edge / EDGE_FADE_DEG, 0, 1) ** 1.5
        m = m[m["alpha"] > 0.02]
        # Nokta boyutu: M4 4 px'ten başlar (daha küçüğünde renk seçilmiyordu), her büyüklük birimi +3 px
        m["px"] = 4 + (m["magnitude"] - MAP_MIN_M) * 3
        # Küçükler büyüklerin üstüne çizilir, büyük bir nokta küçükleri örtmesin
        m = m.sort_values("magnitude", ascending=False)
        # Çizim sırası: ana şoklar altta (her yere yayılırlar), artçılar onların çevresinde kümelendiği için
        # üstte, en seyrek tür olan öncüler en üstte. Ters sıra ana şok rengini baskın yapıp diğer türleri örtüyordu.
        # Her noktanın altında zemin renginde biraz daha büyük bir halka var: üst üste binen noktalar arasında
        # ince bir boşluk kalır, renkler birbirine karışıp tek bir lekeye dönüşmez.
        fig = go.Figure()
        for kind in ["Ana şok", "Artçı", "Öncü"]:
            k = m[m["olay_turu"] == kind]
            # Lejant ayrı, tam renkli bir işaretle (noktaların saydamlığı lejanta geçmesin); aynı grup olduğu
            # için lejanttan bir türe tıklamak o türün noktalarını ve halkalarını birlikte gizler
            fig.add_scattermap(lat=[None], lon=[None], mode="markers", name=kind, legendgroup=kind,
                               legendrank=EVENT_ORDER.index(kind), marker=dict(size=10, color=EVENT_COLORS[kind]))
            fig.add_scattermap(lat=k["latitude"], lon=k["longitude"], mode="markers", legendgroup=kind,
                               showlegend=False, hoverinfo="skip",
                               marker=dict(size=k["px"] + 2.5, color=t.halo, opacity=k["alpha"]))
            fig.add_scattermap(lat=k["latitude"], lon=k["longitude"], mode="markers", name=kind,
                               legendgroup=kind, showlegend=False,
                               marker=dict(size=k["px"], color=EVENT_COLORS[kind], opacity=k["alpha"]),
                               customdata=k[["tarih", "magnitude", "depth_km"]],
                               hovertemplate=f"{kind} · %{{customdata[0]}} · M%{{customdata[1]:.1f}}"
                                             "<br>Derinlik %{customdata[2]:.0f} km<extra></extra>")
        # Merkez üssü halkaları (referanstaki odak gösterimi): dıştan içe açılan saydam halkalar
        for size, alpha in [(78, 0.08), (54, 0.14), (32, 0.24)]:
            fig.add_scattermap(lat=[top.latitude], lon=[top.longitude], mode="markers", hoverinfo="skip",
                               marker=dict(size=size, color=f"rgba({t.ring},{alpha})"), showlegend=False)
        fig.add_scattermap(lat=[top.latitude], lon=[top.longitude], mode="markers", showlegend=False,
                           marker=dict(size=12, color=t.ink),
                           hovertext=f"En büyük deprem · {top_t:%d.%m.%Y} · M{sayi(top.magnitude, 1)}",
                           hoverinfo="text")
        fig = map_layout(fig, 500)
        fig.update_layout(legend=dict(orientation="h", x=0.01, y=0.99))
        chart(fig, key="hero_map")
        stat_strip([
            ("Tarih (TSİ)", f"{top_t:%d.%m.%Y · %H:%M}"),
            ("Yakın yer", nearest_place(top.latitude, top.longitude)),
            ("En büyük", f"M{sayi(top.magnitude, 1)}"),
            ("Derinliği", f"{sayi(top.depth_km, 1)} km"),
            ("M ≥ 6 deprem", tam(len(big))),
        ])

    # ---- Yıllık sayılar
    with st.container(key="glass_hist"):
        h1, h2 = st.columns([2, 1.4], vertical_alignment="center")
        with h1:
            panel_title("Yıllara göre deprem sayısı", "Olay türüne göre yığılmış")
        span = h2.segmented_control("Dönem", ["Tüm dönem", "Son 10 yıl"], default="Tüm dönem",
                                    label_visibility="collapsed", key="hist_span") or "Tüm dönem"
        d = df if span == "Tüm dönem" else df[df["yil"] > df["yil"].max() - 10]
        yearly = d.groupby(["yil", "olay_turu"]).size().reset_index(name="sayi")
        fig = px.bar(yearly, x="yil", y="sayi", color="olay_turu", category_orders={"olay_turu": EVENT_ORDER},
                     color_discrete_map=EVENT_COLORS, labels={"yil": "Yıl", "sayi": "Deprem sayısı", "olay_turu": ""})
        fig.update_traces(marker_line_color=t.surface, marker_line_width=1)   # yığın parçaları arasında ince boşluk
        chart(style(fig, 300), key="hero_hist")
        st.caption("Ani sıçramalar (ör. 1999, 2011, 2023) büyük ölçüde artçılardan geliyor. "
                   "Ana şok sayısı yıllar boyunca çok daha düzgün seyrediyor.")

with right:
    with st.container(key="glass_summary"):
        panel_title("Katalog özeti")
        kpi_cards([("dataset", "Analizdeki deprem", tam(meta["n_temiz"])),
                   ("earthquake", "Ana şok (bağımsız deprem)", tam(n_main))])
        segment_bar("Olay türlerine göre", [(k, counts.get(k, 0), EVENT_COLORS[k]) for k in EVENT_ORDER],
                    f"{yuzde((n_after + n_fore) / max(meta['n_temiz'], 1))} artçı veya öncü")

# Veri kaynağı, dönem ve eşik: sayfanın sonunda küçük bir not
source_note(meta)
