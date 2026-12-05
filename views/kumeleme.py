import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.clustering import (NOISE, cluster_summary, k_distance, name_clusters, quality_scores,
                            run_dbscan, run_kmeans)
from src.ui import PALETTE, TEXT2, cluster_colors, load_all, map_layout, source_note, style

df, ms, meta, _ = load_all()

st.title("1 · Deprem Bölgeleri: Mekânsal Kümeleme")
source_note(meta)
st.markdown(
    "Depremler fay hatları boyunca uzanan **uzun, ince ve düzensiz** şekilli bölgelerde yoğunlaşır. "
    "**DBSCAN** yoğunluğa dayalı çalıştığı için bu şekilleri yakalayabilir ve seyrek noktaları *gürültü* olarak "
    "ayırır. **K-Means** ise her kümeyi bir merkez etrafında yuvarlak kabul eder. Bu sayfada ikisini karşılaştırıyoruz."
)

c1, c2, c3, c4 = st.columns(4)
dataset = c1.radio("Veri", ["Ana şoklar", "Tüm depremler"], horizontal=True,
                   help="Artçılar dahil edilirse büyük depremlerin artçı bulutları kümeleri domine eder.")
min_mag = c2.slider("En küçük büyüklük", float(meta["mc"]), 5.0, float(meta["mc"]), 0.1)
eps = c3.slider("DBSCAN eps (km)", 5, 50, int(meta["varsayilan_eps_km"]), 1,
                help="İki depremin komşu sayılması için en fazla mesafe.")
min_samples = c4.slider("DBSCAN min_samples", 3, 60, int(meta["varsayilan_min_samples"]), 1,
                        help="Bir noktanın çekirdek nokta olması için eps içinde olması gereken en az komşu sayısı.")

base = ms if dataset == "Ana şoklar" else df
data = base[base["magnitude"] >= min_mag - 1e-9][["time_utc", "latitude", "longitude", "depth_km", "magnitude"]]
data = data.reset_index(drop=True)


@st.cache_data(show_spinner="DBSCAN çalışıyor...")
def dbscan_cached(data, eps, min_samples):
    lab = run_dbscan(data, eps, min_samples)
    return lab, name_clusters(data, lab), quality_scores(data, lab)


@st.cache_data(show_spinner="K-Means çalışıyor...")
def kmeans_cached(data, k):
    lab = run_kmeans(data, k)
    return lab, name_clusters(data, lab), quality_scores(data, lab)


lab_db, names_db, q_db = dbscan_cached(data, eps, min_samples)
n_db = int(lab_db.max() + 1)
if n_db < 2:
    st.warning("Bu ayarlarla 2'den az küme çıktı. eps'i büyütmeyi veya min_samples'ı küçültmeyi dene.")
    st.stop()

c1, c2 = st.columns([1, 3])
same_k = c1.checkbox("K-Means için k = DBSCAN küme sayısı", value=True)
k = n_db if same_k else c2.slider("K-Means k", 2, 80, min(n_db, 80))
lab_km, names_km, q_km = kmeans_cached(data, k)

color_all = st.toggle("Tüm kümeleri renklendir", value=False,
                      help="Kapalıyken en büyük 8 küme ayrı renkte, diğerleri gri gösterilir. "
                           "Açıkken 8 renk tekrar eder; komşu kümeler aynı renge düşebilir.")


@st.cache_data(show_spinner=False, max_entries=16)
def cluster_map(data, labels, names, color_all, light=False):
    """Küme haritası. Önbellekte tutulur: aynı ayarlarla sayfa tekrar çizilirken yeniden kurulmaz.

    light=True: karşılaştırma sekmesindeki küçük haritalar için üzerine gelince bilgi göstermeyen,
    tarayıcıya çok daha az veri gönderen sürüm.
    """
    d = data.copy()
    # Tarayıcıya giden veri küçülsün: 3 ondalık ≈ 100 m, harita ölçeğinde fark edilmez
    d["latitude"], d["longitude"] = d["latitude"].round(3), d["longitude"].round(3)
    d["Küme"] = [names[l] for l in labels]
    order = d["Küme"].value_counts().index.tolist()
    order = [n for n in order if n != NOISE] + ([NOISE] if NOISE in order else [])
    colors = cluster_colors(order, NOISE, color_all=color_all)
    # Gürültü en altta çizilsin
    d["_s"] = (d["Küme"] != NOISE).astype(int)
    d = d.sort_values("_s")
    if light:
        # Üzerine gelme bilgisi olmadığından koordinatlar ikili (binary) gider: float32 boyutu yarıya indirir.
        # (Ayrıntılı haritada float32 kullanılmaz: hover verisi metin olarak gittiği için tersine büyütüyor.)
        d = d.astype({"latitude": "float32", "longitude": "float32"})
        fig = px.scatter_map(d, lat="latitude", lon="longitude", color="Küme", category_orders={"Küme": order},
                             color_discrete_map=colors, opacity=0.8)
        fig.update_traces(marker=dict(size=4), hoverinfo="skip", hovertemplate=None)
        return map_layout(fig, 380, zoom=4.7).update_layout(showlegend=False), d
    d["tarih"] = d["time_utc"].dt.strftime("%Y-%m-%d")
    fig = px.scatter_map(d, lat="latitude", lon="longitude", color="Küme", category_orders={"Küme": order},
                         color_discrete_map=colors, opacity=0.8,
                         hover_data={"tarih": True, "magnitude": ":.1f", "depth_km": ":.0f",
                                     "latitude": False, "longitude": False},
                         labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "tarih": "Tarih"})
    fig.update_traces(marker=dict(size=5))
    # Lejantta yalnızca renkli kümeler + gürültü (gri kümeleri tek tek listelemeye gerek yok)
    shown = set(order[:8]) | {NOISE}
    for tr in fig.data:
        if not color_all and tr.name not in shown:
            tr.showlegend = False
    return map_layout(fig, 560, zoom=4.7), d


def tab_dbscan():
    """DBSCAN sonuçları ve küme özetleri."""
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Küme sayısı", n_db)
    m2.metric("Gürültü oranı", f"%{(lab_db == -1).mean() * 100:.0f}")
    m3.metric("Silhouette", f"{q_db['silhouette']:.2f}")
    m4.metric("Davies-Bouldin", f"{q_db['davies_bouldin']:.2f}")
    fig, d_db = cluster_map(data, lab_db, names_db, color_all)
    st.plotly_chart(fig, width="stretch")
    st.caption("Kümeler, ağırlık merkezine en yakın il veya bölgenin adıyla isimlendirildi. Gri noktalar 9. ve "
               "sonraki kümeler, en açık gri noktalar gürültü (hiçbir yoğun bölgeye ait olmayan depremler).")
    st.subheader("Küme özetleri")
    st.dataframe(cluster_summary(d_db, "Küme").rename(columns={
        "deprem_sayisi": "Deprem", "ort_buyukluk": "Ort. M", "en_buyuk": "En büyük M",
        "ort_derinlik_km": "Ort. derinlik", "medyan_derinlik_km": "Medyan derinlik",
        "merkez_enlem": "Merkez enlem", "merkez_boylam": "Merkez boylam"}),
        hide_index=True, width="stretch", height=320)


def tab_kmeans():
    """K-Means sonuçları."""
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Küme sayısı (k)", k)
    m2.metric("Gürültü oranı", "%0", help="K-Means her noktayı mutlaka bir kümeye atar.")
    m3.metric("Silhouette", f"{q_km['silhouette']:.2f}")
    m4.metric("Davies-Bouldin", f"{q_km['davies_bouldin']:.2f}")
    fig, _ = cluster_map(data, lab_km, names_km, color_all)
    st.plotly_chart(fig, width="stretch")
    st.caption("K-Means alanı Voronoi hücrelerine böler: bir fay hattını birkaç parçaya bölebilir, denizdeki "
               "seyrek depremleri bile en yakın merkeze bağlar.")


def tab_karsilastirma():
    """İki yöntemin ölçütleri ve yan yana haritaları."""
    comp = pd.DataFrame({
        "Ölçüt": ["Küme sayısı", "Gürültü olarak ayrılan", "Silhouette (yüksek iyi)", "Davies-Bouldin (düşük iyi)",
                  "Küme şekli varsayımı", "Önceden küme sayısı gerekir mi?"],
        "DBSCAN": [str(n_db), f"%{(lab_db == -1).mean() * 100:.0f}", f"{q_db['silhouette']:.2f}",
                   f"{q_db['davies_bouldin']:.2f}", "Serbest (uzun, ince, kıvrımlı olabilir)", "Hayır"],
        "K-Means": [str(k), "%0", f"{q_km['silhouette']:.2f}", f"{q_km['davies_bouldin']:.2f}",
                    "Yuvarlak / dışbükey", "Evet (k)"],
    })
    st.dataframe(comp, hide_index=True, width="stretch")
    better_sil = "K-Means" if q_km["silhouette"] > q_db["silhouette"] else "DBSCAN"
    st.markdown(
        f"**Silhouette skoru {better_sil} lehine çıkıyor.** Bu, K-Means'in daha iyi olduğu anlamına gelmiyor: "
        "silhouette, kümelerin *yuvarlak ve birbirinden uzak* olduğunu varsayan bir ölçüttür. Fay hatları gibi "
        "uzun ve ince kümelerde, bir kümenin iki ucundaki noktalar birbirinden uzak olduğu için silhouette düşer. "
        "Yani **ölçüt de yöntem gibi bir varsayım taşır** ve değerlendirmede alan bilgisi (haritada kümelerin "
        "bilinen fay zonlarıyla örtüşmesi) en az skor kadar önemlidir."
    )
    # Yan yana küçük haritalar (hafif sürüm: üzerine gelince bilgi yok, veri ~5 kat az)
    a, b = st.columns(2)
    with a:
        st.markdown("**DBSCAN**")
        st.plotly_chart(cluster_map(data, lab_db, names_db, color_all, light=True)[0],
                        width="stretch", key="cmp_db")
    with b:
        st.markdown("**K-Means**")
        st.plotly_chart(cluster_map(data, lab_km, names_km, color_all, light=True)[0],
                        width="stretch", key="cmp_km")


def tab_eps():
    """k-mesafe grafiğiyle eps seçimi."""
    st.markdown(
        f"Her deprem için **{min_samples}. en yakın komşusuna** olan mesafe hesaplanıp küçükten büyüğe sıralanır. "
        "Eğrinin dirsek yaptığı (aniden dikleştiği) nokta, yoğun bölgelerle seyrek bölgeleri ayıran mesafedir ve "
        "eps için iyi bir başlangıç değeridir."
    )

    @st.cache_data(show_spinner="Komşu mesafeleri hesaplanıyor...")
    def kd(data, k):
        return k_distance(data, k)

    dist = kd(data, min_samples)
    step = max(1, len(dist) // 2000)          # sıralı eğri: ~2000 nokta şekli birebir korur
    idx = np.unique(np.r_[np.arange(0, len(dist), step), len(dist) - 1])
    kdf = pd.DataFrame({"Sıra": idx, "Mesafe (km)": dist[idx]})
    fig = px.line(kdf, x="Sıra", y="Mesafe (km)", color_discrete_sequence=[PALETTE[0]])
    fig.add_hline(y=eps, line_dash="dot", line_color=TEXT2, annotation_text=f"seçili eps = {eps} km")
    fig.update_yaxes(range=[0, min(150, float(np.percentile(dist, 99)))])
    st.plotly_chart(style(fig, 380, legend=False), width="stretch")


# on_change="rerun": yalnızca açık sekmenin içeriği çizilir (önceden 4 harita birden, ~4 MB gidiyordu)
tab1, tab2, tab3, tab4 = st.tabs(["DBSCAN", "K-Means", "Karşılaştırma", "eps nasıl seçilir?"],
                                 on_change="rerun", key="kumeleme_sekme")
for tab, render in [(tab1, tab_dbscan), (tab2, tab_kmeans), (tab3, tab_karsilastirma), (tab4, tab_eps)]:
    if tab.open:
        with tab:
            render()
