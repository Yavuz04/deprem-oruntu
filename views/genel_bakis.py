import plotly.express as px
import streamlit as st

from src.ui import PALETTE, load_all, map_layout, source_note, style

df, ms, meta, _ = load_all()

st.title("Türkiye Deprem Verisinden Örüntü Madenciliği")
st.markdown(
    "Bu uygulama, Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde **üç tür örüntü** arar: "
    "depremlerin **mekânda** nasıl kümelendiğini (DBSCAN), büyük depremlerin **zamanda** nasıl artçı dizileri "
    "ürettiğini (Gardner-Knopoff, Omori) ve deprem özellikleri arasındaki **birliktelikleri** (FP-Growth)."
)
source_note(meta)

counts = meta["olay_turu_sayilari"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Analizdeki deprem", f"{meta['n_temiz']:,}".replace(",", "."))
c2.metric("Ana şok", f"{counts.get('Ana şok', 0):,}".replace(",", "."))
c3.metric("Artçı + öncü", f"{counts.get('Artçı', 0) + counts.get('Öncü', 0):,}".replace(",", "."))
c4.metric("Tamamlanmışlık (Mc)", f"{meta['mc']:.1f}")
c5.metric("b-değeri", f"{meta['b_degeri']:.2f}", help="Gutenberg-Richter: log N = a − b·M. Tektonik bölgelerde ~1 beklenir.")

left, right = st.columns([3, 2])
with left:
    st.subheader("M ≥ 4 depremler")
    big = df.loc[df["magnitude"] >= 4, ["time_utc", "latitude", "longitude", "magnitude", "depth_km", "olay_turu"]]
    # Tarayıcıya giden veri küçülsün: koordinatta 3 ondalık ≈ 100 m, derinlik tam sayı yeterli
    big = big.round({"latitude": 3, "longitude": 3, "magnitude": 1, "depth_km": 0})
    big["tarih"] = big["time_utc"].dt.strftime("%Y-%m-%d")
    fig = px.scatter_map(big, lat="latitude", lon="longitude", color="olay_turu", size="magnitude",
                         size_max=12, opacity=0.75, category_orders={"olay_turu": ["Ana şok", "Artçı", "Öncü"]},
                         color_discrete_map={"Ana şok": PALETTE[0], "Artçı": PALETTE[1], "Öncü": PALETTE[2]},
                         hover_data={"tarih": True, "magnitude": ":.1f", "depth_km": ":.0f",
                                     "latitude": False, "longitude": False, "olay_turu": False},
                         labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "tarih": "Tarih"})
    st.plotly_chart(map_layout(fig, 480), width="stretch")
with right:
    st.subheader("Yıllara göre deprem sayısı")
    yearly = df.groupby(["yil", "olay_turu"]).size().reset_index(name="sayi")
    fig = px.bar(yearly, x="yil", y="sayi", color="olay_turu",
                 category_orders={"olay_turu": ["Ana şok", "Artçı", "Öncü"]},
                 color_discrete_sequence=PALETTE, labels={"yil": "Yıl", "sayi": "Deprem sayısı", "olay_turu": ""})
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=1)
    st.plotly_chart(style(fig, 440), width="stretch")
    st.caption("Ani sıçramalar (ör. 1999, 2011, 2023) büyük ölçüde artçılardan geliyor. "
               "Ana şok sayısı yıllar boyunca çok daha düzgün seyrediyor.")

st.subheader("Proje akışı")
st.markdown(
    """
| Adım | Ne yapılıyor | Sayfa |
|---|---|---|
| Ön işleme | Eksik/aykırı/tekrarlı kayıtların temizlenmesi, büyüklük türleri, Mc ve b-değeri, öznitelik türetme | Veri ve Ön İşleme |
| 1 · Kümeleme | Ana şokların DBSCAN ile deprem bölgelerine ayrılması, K-Means ile karşılaştırma | Deprem Bölgeleri |
| 2 · Artçı analizi | Gardner-Knopoff ile ana şok/artçı ayrımı, Omori yasası, Båth yasası, üretkenlik | Artçı Analizi |
| 3 · Birliktelik kuralları | Ana şok özelliklerinden FP-Growth ile kural çıkarma, ki-kare ile doğrulama | Birliktelik Kuralları |
"""
)
st.info("Bu çalışma **deprem tahmini yapmaz**. Amaç, geçmiş katalogda var olan örüntüleri keşfetmek ve "
        "sismolojideki bilinen yasalarla karşılaştırmaktır.", icon=":material/info:")
