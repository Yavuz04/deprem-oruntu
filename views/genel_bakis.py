import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.geo import nearest_place
from src.ui import (EVENT_COLORS, EVENT_ORDER, T, chart, icon_rows, kpi_cards, load_all, map_layout, page_header,
                    panel_title, sayi, segment_bar, stat_strip, style, tam, yuzde)

df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)
HEAT_RADIUS = 10     # ısı katmanında bir hücrenin etki yarıçapı (piksel)
HEAT_ZMAX = 35       # bu toplam log-ağırlıkta renk doyar; küçültmek haritayı daha "sıcak" yapar

page_header("Türkiye Deprem Verisinden Örüntü Madenciliği", "Genel bakış", meta)
st.markdown(
    "Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde **üç tür örüntü** aranıyor: "
    "depremlerin **mekânda** nasıl kümelendiği (DBSCAN, K-Means), büyük depremlerin **zamanda** nasıl artçı "
    "dizileri ürettiği (Gardner-Knopoff, Omori) ve deprem özellikleri arasındaki **birliktelikler** (FP-Growth)."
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
        panel_title("Deprem yoğunluğu", "Belirgin bölgeler ana şokların yoğunlaştığı kuşaklar. Noktalar M ≥ 6 "
                                        "depremler, halkalar katalogdaki en büyük deprem.")
        # Isı katmanı: binlerce üst üste binen nokta yerine yoğunluk. Seyrek yerler şeffaf kaldığı için katalog
        # kutusunun (enlem 35–43°, boylam 25–45,5°) düz kenarları görünmüyor, fay kuşakları öne çıkıyor.
        # Ana şoklar kullanılıyor: artçı bulutları (ör. 2023) haritayı tek bir noktaya kilitlemesin.
        # 0,1°'lik hücrelerde say, log ağırlık ver: tek tük depremler şeffaf kalır, yoğun kuşaklar doymadan parlar
        cell = ms[["latitude", "longitude"]].mul(10).round().div(10)
        dens = cell.groupby(["latitude", "longitude"]).size().rename("n").reset_index()
        dens["w"] = np.log1p(dens["n"]).astype("float32")
        fig = px.density_map(dens, lat="latitude", lon="longitude", z="w", radius=HEAT_RADIUS, opacity=0.9,
                             color_continuous_scale=t.heat)
        fig.update_traces(zmin=0, zmax=HEAT_ZMAX, hoverinfo="skip", hovertemplate=None)
        fig.update_coloraxes(showscale=False)
        # Büyük depremler tek tek: üzerine gelince ayrıntı
        m = big[["time_utc", "latitude", "longitude", "magnitude", "depth_km", "olay_turu"]].copy()
        m["tarih"] = m["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
        fig.add_scattermap(lat=m["latitude"], lon=m["longitude"], mode="markers", name="M ≥ 6 deprem",
                           marker=dict(size=(m["magnitude"] - 5) * 6, color=t.ink, opacity=0.85),
                           customdata=m[["tarih", "magnitude", "depth_km", "olay_turu"]],
                           hovertemplate="%{customdata[0]} · M%{customdata[1]:.1f}<br>Derinlik %{customdata[2]:.0f} km"
                                         " · %{customdata[3]}<extra></extra>")
        # Merkez üssü halkaları (referanstaki odak gösterimi): dıştan içe açılan saydam halkalar
        for size, alpha in [(78, 0.08), (54, 0.14), (32, 0.24)]:
            fig.add_scattermap(lat=[top.latitude], lon=[top.longitude], mode="markers", hoverinfo="skip",
                               marker=dict(size=size, color=f"rgba({t.ring},{alpha})"), showlegend=False)
        fig.add_scattermap(lat=[top.latitude], lon=[top.longitude], mode="markers", showlegend=False,
                           marker=dict(size=12, color=t.ink),
                           hovertext=f"En büyük deprem · {top_t:%d.%m.%Y} · M{sayi(top.magnitude, 1)}",
                           hoverinfo="text")
        chart(map_layout(fig, 500).update_layout(showlegend=False), key="hero_map")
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
        icon_rows("Temel ölçüler", [
            ("tune", f"Mc = {sayi(meta['mc'], 1)}",
             "Tamamlanmışlık büyüklüğü: altındaki depremler eksik kayıtlı olduğu için analize alınmadı."),
            ("show_chart", f"b = {sayi(meta['b_degeri'], 2)}",
             "Gutenberg-Richter eğimi (log N = a − b·M). Tektonik bölgelerde ~1 beklenir."),
            ("schedule", pd.Timestamp(meta["son_olay"][:10]).strftime("%d.%m.%Y"), "Katalogdaki son deprem"),
            ("info", "Tahmin yapmaz",
             "Amaç geçmiş katalogdaki örüntüleri keşfetmek ve sismolojideki bilinen yasalarla karşılaştırmak."),
        ])

# ---- Proje akışı
st.html('<div class="dz-panel-title" style="margin-top:8px"><span class="dz-dot"></span><div><h3>Proje akışı</h3>'
        '<p class="dz-panel-sub">Bir adımın sayfasına gitmek için karttaki bağlantıya tıkla.</p></div></div>')
steps = [
    ("Ön işleme", "Eksik, aykırı ve tekrarlı kayıtların temizlenmesi; Mc ve b-değeri; öznitelik türetme.",
     "views/veri_on_isleme.py", "Veri ve Ön İşleme", "cleaning_services"),
    ("1 · Kümeleme", "Ana şokların DBSCAN ile deprem bölgelerine ayrılması, K-Means ile karşılaştırma.",
     "views/kumeleme.py", "Deprem Bölgeleri", "scatter_plot"),
    ("2 · Artçı analizi", "Gardner-Knopoff ile ana şok/artçı ayrımı; Omori, Båth ve üretkenlik yasaları.",
     "views/artci.py", "Artçı Analizi", "timeline"),
    ("3 · Birliktelik kuralları", "Ana şok özelliklerinden FP-Growth ile kural çıkarma, ki-kare ile doğrulama.",
     "views/kurallar.py", "Birliktelik Kuralları", "account_tree"),
]
for i, (col, (title, desc, page, label, icon)) in enumerate(zip(st.columns(4), steps)):
    with col.container(key=f"step_{i}", height="stretch"):
        st.html(f'<span class="dz-step-no"><span class="dz-ico">{icon}</span></span>'
                f'<p class="dz-step-title">{title}</p><p class="dz-step-desc">{desc}</p>')
        st.page_link(page, label=label, icon=":material/arrow_forward:")
