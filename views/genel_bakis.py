import plotly.express as px
import streamlit as st

from src.ui import PALETTE, chart, load_all, map_layout, sayi, source_note, style, tam

df, ms, meta, _ = load_all()

st.title("Türkiye Deprem Verisinden Örüntü Madenciliği")
st.markdown(
    "Bu uygulama, Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde **üç tür örüntü** arar: "
    "depremlerin **mekânda** nasıl kümelendiğini (DBSCAN, K-Means), büyük depremlerin **zamanda** nasıl artçı "
    "dizileri ürettiğini (Gardner-Knopoff, Omori) ve deprem özellikleri arasındaki **birliktelikleri** (FP-Growth)."
)
source_note(meta)

counts = meta["olay_turu_sayilari"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Analizdeki deprem", tam(meta["n_temiz"]), help="Temizleme ve Mc filtresinden sonra kalan depremler.")
c2.metric("Ana şok", tam(counts.get("Ana şok", 0)), help="Başka bir depremin artçısı ya da öncüsü olmayan depremler.")
c3.metric("Artçı + öncü", tam(counts.get("Artçı", 0) + counts.get("Öncü", 0)))
c4.metric("Tamamlanmışlık (Mc)", sayi(meta["mc"], 1),
          help="Bu büyüklüğün altındaki depremler katalogda eksik kayıtlı olduğu için analize alınmadı.")
c5.metric("b-değeri", sayi(meta["b_degeri"], 2),
          help="Gutenberg-Richter: log N = a − b·M. Tektonik bölgelerde ~1 beklenir.")

left, right = st.columns([3, 2])
with left:
    st.subheader("M ≥ 4 depremler")
    big = df.loc[df["magnitude"] >= 4, ["time_utc", "latitude", "longitude", "magnitude", "depth_km", "olay_turu"]]
    # Tarayıcıya giden veri küçülsün: koordinatta 3 ondalık ≈ 100 m, derinlik tam sayı yeterli
    big = big.round({"latitude": 3, "longitude": 3, "magnitude": 1, "depth_km": 0})
    big["tarih"] = big["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
    fig = px.scatter_map(big, lat="latitude", lon="longitude", color="olay_turu", size="magnitude",
                         size_max=12, opacity=0.75, category_orders={"olay_turu": ["Ana şok", "Artçı", "Öncü"]},
                         color_discrete_map={"Ana şok": PALETTE[0], "Artçı": PALETTE[1], "Öncü": PALETTE[2]},
                         hover_data={"tarih": True, "magnitude": ":.1f", "depth_km": ":.0f",
                                     "latitude": False, "longitude": False, "olay_turu": False},
                         labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "tarih": "Tarih",
                                 "olay_turu": "Tür"})
    chart(map_layout(fig, 480))
    st.caption("Noktanın büyüklüğü depremin büyüklüğünü gösterir. Üzerine gelince tarih ve derinlik görünür; "
               "fare tekerleğiyle yakınlaştırabilirsin.")
with right:
    st.subheader("Yıllara göre deprem sayısı")
    yearly = df.groupby(["yil", "olay_turu"]).size().reset_index(name="sayi")
    fig = px.bar(yearly, x="yil", y="sayi", color="olay_turu",
                 category_orders={"olay_turu": ["Ana şok", "Artçı", "Öncü"]},
                 color_discrete_sequence=PALETTE, labels={"yil": "Yıl", "sayi": "Deprem sayısı", "olay_turu": ""})
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=1)
    chart(style(fig, 440))
    st.caption("Ani sıçramalar (ör. 1999, 2011, 2023) büyük ölçüde artçılardan geliyor. "
               "Ana şok sayısı yıllar boyunca çok daha düzgün seyrediyor.")

st.subheader("Proje akışı")
st.caption("Bir adımın sayfasına gitmek için kutudaki bağlantıya tıkla.")
steps = [
    ("Ön işleme", "Eksik, aykırı ve tekrarlı kayıtların temizlenmesi; Mc ve b-değeri; öznitelik türetme.",
     "views/veri_on_isleme.py", "Veri ve Ön İşleme", ":material/cleaning_services:"),
    ("1 · Kümeleme", "Ana şokların DBSCAN ile deprem bölgelerine ayrılması, K-Means ile karşılaştırma.",
     "views/kumeleme.py", "Deprem Bölgeleri", ":material/scatter_plot:"),
    ("2 · Artçı analizi", "Gardner-Knopoff ile ana şok/artçı ayrımı; Omori, Båth ve üretkenlik yasaları.",
     "views/artci.py", "Artçı Analizi", ":material/timeline:"),
    ("3 · Birliktelik kuralları", "Ana şok özelliklerinden FP-Growth ile kural çıkarma, ki-kare ile doğrulama.",
     "views/kurallar.py", "Birliktelik Kuralları", ":material/account_tree:"),
]
for col, (title, desc, page, label, icon) in zip(st.columns(4), steps):
    with col.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.caption(desc)
        st.page_link(page, label=label, icon=icon)

st.info("Bu çalışma **deprem tahmini yapmaz**. Amaç, geçmiş katalogda var olan örüntüleri keşfetmek ve "
        "sismolojideki bilinen yasalarla karşılaştırmaktır.", icon=":material/info:")
