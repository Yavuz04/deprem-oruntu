import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui import PALETTE, TEXT2, load_all, source_note, style

df, ms, meta, pre_mc = load_all()

st.title("Veri ve Ön İşleme")
source_note(meta)
if meta.get("mod") == "canli":
    intro = ("Veri AFAD'ın deprem servisinden canlı olarak çekiliyor ve her güncellemede aşağıdaki adımlardan "
             "yeniden geçiriliyor.")
else:
    intro = "Ham katalog birden fazla kurumun (USGS, EMSC, ISC) kayıtlarının birleşimidir."
st.markdown(intro + " Her adımın kaç kaydı etkilediği tabloda görülüyor.")

steps = pd.DataFrame(meta["adimlar"])
c1, c2 = st.columns([3, 2])
with c1:
    st.dataframe(steps.rename(columns={"adım": "Adım", "açıklama": "Açıklama", "önce": "Önce",
                                       "sonra": "Sonra", "silinen": "Silinen"}),
                 hide_index=True, use_container_width=True,
                 column_config={"Açıklama": st.column_config.TextColumn(width="large")})
with c2:
    fig = px.bar(steps, y="adım", x="sonra", orientation="h", text="sonra",
                 labels={"adım": "", "sonra": "Kalan kayıt"}, color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, steps["sonra"].max() * 1.25])
    st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)

st.subheader("Büyüklük–frekans dağılımı ve tamamlanmışlık (Mc)")
mc, b = meta["mc"], meta["b_degeri"]
m = np.round(pre_mc["magnitude"].to_numpy(), 1)
bins = np.round(np.arange(m.min(), m.max() + 0.1, 0.1), 1)
noncum = np.array([(m == x).sum() for x in bins])
cum = np.array([(m >= x - 1e-9).sum() for x in bins])
n_mc = (m >= mc - 1e-9).sum()
a = np.log10(n_mc) + b * mc
fit_x = bins[bins >= mc]
fig = go.Figure()
fig.add_bar(x=bins, y=noncum, name="Her büyüklükteki deprem sayısı", marker_color=PALETTE[0], opacity=0.55)
fig.add_scatter(x=bins, y=cum, name="Kümülatif (≥ M)", mode="markers", marker=dict(color=PALETTE[1], size=8))
fig.add_scatter(x=fit_x, y=10 ** (a - b * fit_x), name=f"Gutenberg-Richter uyumu (b = {b:.2f})",
                mode="lines", line=dict(color="#191919", width=2, dash="dash"))
fig.add_vline(x=mc, line_color=TEXT2, line_dash="dot",
              annotation_text=f"Mc = {mc:.1f}", annotation_position="top right")
fig.update_yaxes(type="log", title="Deprem sayısı (log)")
fig.update_xaxes(title="Büyüklük")
st.plotly_chart(style(fig, 420), use_container_width=True)
st.markdown(
    f"- **Mc (tamamlanmışlık büyüklüğü):** Maksimum eğrilik yöntemiyle **{mc:.1f}** bulundu. Bu değerin altındaki "
    "depremler ağ tarafından eksik kaydedildiği için (grafikte sol tarafta sayıların düşmesi) analizden çıkarıldı.\n"
    f"- **b-değeri:** Aki-Utsu en çok olabilirlik yöntemiyle **{b:.3f} ± {meta['b_hata']:.3f}**. Tektonik "
    "bölgeler için literatürde ~1 beklenir; sonuç bununla uyumlu, yani temizlenmiş katalog tutarlı görünüyor."
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Büyüklük türleri")
    g = df["mag_group"].value_counts().reset_index()
    g.columns = ["Tür", "Sayı"]
    fig = px.bar(g, x="Sayı", y="Tür", orientation="h", text="Sayı", color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(range=[0, g["Sayı"].max() * 1.2])
    st.plotly_chart(style(fig, 320, legend=False), use_container_width=True)
    st.caption("Katalog farklı büyüklük ölçeklerini (Md, ML, mb, Mw...) karıştırıyor. Bu çalışmada kurumların "
               "verdiği büyüklük kullanıldı; ölçekleri tek bir Mw'ye dönüştürmek geliştirme önerisi olarak bırakıldı.")
with c2:
    st.subheader("Derinlik dağılımı")
    d = df[df["depth_km"] <= 60].copy()
    d["derinlik_turu"] = np.where(d["fixed_depth"], "Sabitlenmiş derinlik (0/5/10/33 km)", "Çözülmüş derinlik")
    fig = px.histogram(d, x="depth_km", color="derinlik_turu", nbins=60,
                       color_discrete_sequence=[PALETTE[0], PALETTE[1]],
                       labels={"depth_km": "Derinlik (km)", "derinlik_turu": ""})
    fig.update_layout(bargap=0.05)
    fig.update_yaxes(title="Deprem sayısı")
    st.plotly_chart(style(fig, 320), use_container_width=True)
    st.caption(f"Depremlerin %{meta['sabit_derinlik_orani'] * 100:.0f} kadarı tam 0, 5, 10 veya 33 km'de. Bunlar "
               "gerçek ölçüm değil, derinliğin çözülemediği durumlarda kurumların atadığı varsayılan değerler. "
               "Derinlik sınıflarını yorumlarken bu dikkate alındı.")

st.subheader("Türetilmiş öznitelikler")
st.markdown(
    "Ham sütunlardan (zaman, enlem, boylam, derinlik, büyüklük) aşağıdaki öznitelikler türetildi: "
    "**yıl, ay, saat (Türkiye saati), mevsim, gün dilimi, dönem, derinlik sınıfı, büyüklük sınıfı, "
    "bir önceki depremden geçen süre**. Artçı analizi sonrasında ana şoklara **artçı sınıfı** ve "
    "kümeleme sonrasında **bölge** eklendi."
)
cols = ["time_utc", "latitude", "longitude", "depth_km", "magnitude", "mag_group", "mevsim", "gun_dilimi",
        "donem", "derinlik_sinifi", "buyukluk_sinifi", "olay_turu"]
st.dataframe(df[cols].tail(200).iloc[::-1], hide_index=True, use_container_width=True, height=300)
st.download_button("Temizlenmiş veriyi CSV olarak indir", df[cols].to_csv(index=False).encode("utf-8"),
                   file_name="temiz_deprem_katalogu.csv", mime="text/csv")
