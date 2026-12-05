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
                 hide_index=True, width="stretch",
                 column_config={"Açıklama": st.column_config.TextColumn(width="large")})
with c2:
    fig = px.bar(steps, y="adım", x="sonra", orientation="h", text="sonra",
                 labels={"adım": "", "sonra": "Kalan kayıt"}, color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, steps["sonra"].max() * 1.25])
    st.plotly_chart(style(fig, 300, legend=False), width="stretch")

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
st.plotly_chart(style(fig, 420), width="stretch")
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
    st.plotly_chart(style(fig, 320, legend=False), width="stretch")
    st.caption("Katalog farklı büyüklük ölçeklerini (Md, ML, mb, Mw...) karıştırıyor. Bu çalışmada kurumların "
               "verdiği büyüklük kullanıldı; ölçekleri tek bir Mw'ye dönüştürmek geliştirme önerisi olarak bırakıldı.")
with c2:
    st.subheader("Derinlik dağılımı")
    # Histogram sunucuda hesaplanıyor: önceden ~45 bin derinlik değeri tarayıcıya gönderilip orada sayılıyordu
    d = df[df["depth_km"] <= 60]
    edges = np.arange(0, 61, 1.0)
    fig = go.Figure()
    for fixed, name, color in [(True, "Sabitlenmiş derinlik (0/5/10/33 km)", PALETTE[0]),
                               (False, "Çözülmüş derinlik", PALETTE[1])]:
        counts, _ = np.histogram(d.loc[d["fixed_depth"] == fixed, "depth_km"], bins=edges)
        fig.add_bar(x=edges[:-1] + 0.5, y=counts, width=0.95, name=name, marker_color=color,
                    hovertemplate="%{x:.0f} km: %{y:,} deprem<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Derinlik (km)")
    fig.update_yaxes(title="Deprem sayısı")
    st.plotly_chart(style(fig, 320), width="stretch")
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
st.dataframe(df[cols].tail(200).iloc[::-1], hide_index=True, width="stretch", height=300)
# CSV yalnızca düğmeye basılınca üretilir (önceden her sayfa açılışında ~50 bin satır CSV'ye çevriliyordu)
st.download_button("Temizlenmiş veriyi CSV olarak indir", lambda: df[cols].to_csv(index=False).encode("utf-8"),
                   file_name="temiz_deprem_katalogu.csv", mime="text/csv", on_click="ignore")
