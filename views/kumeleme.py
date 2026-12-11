import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.neighbors import BallTree

from src.clustering import (NOISE, cluster_summary, k_distance, name_clusters, quality_scores,
                            run_dbscan, run_kmeans)
from src.config import EARTH_RADIUS_KM
from src.ui import (PALETTE, T, chart, cluster_colors, ders_notu, load_all, map_layout, page_header, sayi, style,
                    tablo, tam, yuzde)

df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)

page_header("Deprem Bölgeleri: Mekânsal Kümeleme", "Analiz 1 · Kümeleme", meta)
st.markdown(
    "Depremler fay hatları boyunca uzanan **uzun, ince ve düzensiz** şekilli bölgelerde yoğunlaşır. "
    "**DBSCAN** yoğunluğa dayalı çalıştığı için bu şekilleri yakalayabilir ve seyrek noktaları *gürültü* olarak "
    "ayırır. **K-Means** ise her kümeyi bir merkez etrafında yuvarlak kabul eder. Bu sayfada ikisini "
    "karşılaştırıyoruz. Aşağıdaki ayarları değiştirince sonuçlar anında yeniden hesaplanır."
)

with st.container(key="glass_controls_db"):
    c1, c2, c3, c4 = st.columns(4)
    dataset = c1.radio("Veri", ["Ana şoklar", "Tüm depremler"], horizontal=True,
                       help="Artçılar dahil edilirse büyük depremlerin artçı bulutları kümeleri domine eder.")
    min_mag = c2.slider("En küçük büyüklük", float(meta["mc"]), 5.0, float(meta["mc"]), 0.1, format="%.1f",
                        help="Yalnızca bu büyüklük ve üstündeki depremler kümelenir.")
    eps = c3.slider("DBSCAN eps (km)", 5, 50, int(meta["varsayilan_eps_km"]), 1,
                    help="İki depremin komşu sayılması için aralarındaki en fazla mesafe.")
    min_samples = c4.slider("DBSCAN min_samples", 3, 60, int(meta["varsayilan_min_samples"]), 1,
                            help="Bir noktanın çekirdek nokta sayılması için eps yarıçapında olması gereken "
                                 "en az nokta sayısı (kendisi dahil).")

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

with st.container(key="glass_controls_km"):
    c1, c2, c3 = st.columns([3, 2, 3])
    same_k = c1.toggle("K-Means için k = DBSCAN küme sayısı", value=True,
                       help="Açıkken iki yöntem aynı sayıda kümeyle karşılaştırılır. Kapatırsan k'yı kendin seçersin.")
    k = n_db if same_k else c2.slider("K-Means k", 2, 80, min(n_db, 80))
    color_all = c3.toggle("DBSCAN'de tüm kümeleri renklendir", value=False,
                          help="Kapalıyken en büyük 8 küme ayrı renkte, diğerleri gri gösterilir. "
                               "Açıkken 8 renk tekrar eder; komşu kümeler aynı renge düşebilir.")
lab_km, names_km, q_km = kmeans_cached(data, k)


@st.cache_data(show_spinner=False, max_entries=16)
def cluster_map(data, labels, names, color_all, light=False, tema=None):
    """Küme haritası. Önbellekte tutulur: aynı ayarlarla sayfa tekrar çizilirken yeniden kurulmaz.
    tema: yalnızca önbellek anahtarı için (renkler temaya bağlı; koyu ve açık haritalar ayrı saklanır).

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
        return map_layout(fig, 380, zoom=3.9).update_layout(showlegend=False), d
    d["tarih"] = d["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
    fig = px.scatter_map(d, lat="latitude", lon="longitude", color="Küme", category_orders={"Küme": order},
                         color_discrete_map=colors, opacity=0.8,
                         hover_data={"tarih": True, "magnitude": ":.1f", "depth_km": ":.0f",
                                     "latitude": False, "longitude": False},
                         labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "tarih": "Tarih"})
    fig.update_traces(marker=dict(size=5))
    # Lejantta yalnızca en büyük 8 küme + gürültü (onlarca kümeyi tek tek listelemek haritayı kapatır)
    shown = set(order[:8]) | {NOISE}
    for tr in fig.data:
        if tr.name not in shown:
            tr.showlegend = False
    return map_layout(fig, 560, zoom=4.6), d


def metrik_satiri(n_kume, gurultu, q, k_etiket="Küme sayısı", gurultu_help=None):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(k_etiket, n_kume)
    m2.metric("Gürültü oranı", yuzde(gurultu), help=gurultu_help)
    m3.metric("Silhouette", sayi(q["silhouette"], 2), help="−1 ile 1 arası; yüksek olması iyi. Formülü "
              "Karşılaştırma sekmesindeki yöntem notunda.")
    m4.metric("Davies-Bouldin", sayi(q["davies_bouldin"], 2), help="0 ve üstü; düşük olması iyi.")


# ------------------------------------------------------------------ DBSCAN
@st.cache_data(show_spinner=False)
def nokta_turleri(data, eps, min_samples, labels):
    """DBSCAN nokta türleri: çekirdek (eps içinde en az min_samples nokta), sınır (çekirdeğe komşu), gürültü."""
    coords = np.radians(data[["latitude", "longitude"]].to_numpy())
    cnt = BallTree(coords, metric="haversine").query_radius(coords, r=eps / EARTH_RADIUS_KM, count_only=True)
    core = cnt >= min_samples          # sorgu noktanın kendisini de sayar, sklearn DBSCAN ile aynı tanım
    return int(core.sum()), int((~core & (labels >= 0)).sum()), int((labels < 0).sum())


def tab_dbscan():
    """DBSCAN sonuçları ve küme özetleri."""
    with ders_notu("DBSCAN nasıl çalışır?"):
        st.markdown(
            "**DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*, Ester vd. 1996) kümeyi "
            "*yoğun bölge* olarak tanımlar. İki parametresi vardır:\n"
            "- **eps (ε):** bir noktanın komşuluk yarıçapı,\n"
            "- **min_samples (MinPts):** bir bölgenin \"yoğun\" sayılması için ε yarıçapında olması gereken en az "
            "nokta sayısı.\n\n"
            "Bu iki parametreye göre her nokta üç türden birine girer:\n\n"
            "| Nokta türü | Tanım |\n|---|---|\n"
            "| **Çekirdek** | ε yarıçapında en az MinPts nokta var (kendisi dahil) |\n"
            "| **Sınır** | Kendisi çekirdek değil ama bir çekirdek noktanın ε komşuluğunda |\n"
            "| **Gürültü** | Ne çekirdek ne de bir çekirdeğin komşusu; hiçbir kümeye atanmaz |\n\n"
            "**Algoritma:** Ziyaret edilmemiş bir çekirdek nokta seçilir, yeni küme başlatılır ve ε komşuluğundan "
            "*yoğunlukça erişilebilen* tüm noktalar (çekirdeklerin komşuları, onların komşuları...) bu kümeye "
            "eklenir. Çekirdek nokta kalmayınca işlem biter; hiçbir kümeye eklenmeyenler gürültüdür.\n\n"
            "**K-Means'ten farkları:** küme sayısını önceden vermek gerekmez, kümeler her şekilde olabilir "
            "(fay hattı gibi uzun ve kıvrımlı), aykırı noktalar gürültü olarak ayrılır.\n\n"
            "**Bu projede:** Uzaklık, enlem-boylamdan Dünya yüzeyindeki gerçek mesafeyi veren **haversine** "
            "formülüyle ölçüldü; ε km olarak verilip Dünya yarıçapına bölünerek radyana çevrildi. Komşu aramaları "
            "**Ball Tree** veri yapısıyla hızlandırıldı. ε değerinin nasıl seçildiği *eps nasıl seçilir?* "
            "sekmesinde."
        )
    metrik_satiri(n_db, (lab_db == -1).mean(), q_db,
                  gurultu_help="Hiçbir yoğun bölgeye ait olmayan (dağınık) depremlerin oranı.")
    core, border, noise = nokta_turleri(data, eps, min_samples, lab_db)
    st.caption(f"Nokta türleri: **{tam(core)}** çekirdek · **{tam(border)}** sınır · **{tam(noise)}** gürültü "
               f"(toplam {tam(len(data))} deprem)")
    fig, d_db = cluster_map(data, lab_db, names_db, color_all, tema=t.ad)
    chart(fig)
    st.caption("Kümeler, ağırlık merkezine en yakın il veya bölgenin adıyla isimlendirildi. Gri noktalar 9. ve "
               "sonraki kümeler, zemine yakın soluk gri noktalar gürültü (hiçbir yoğun bölgeye ait olmayan depremler).")
    st.subheader("Küme özetleri")
    summary = cluster_summary(d_db, "Küme").rename(columns={
        "deprem_sayisi": "Deprem", "ort_buyukluk": "Ort. büyüklük", "en_buyuk": "En büyük",
        "ort_derinlik_km": "Ort. derinlik (km)", "medyan_derinlik_km": "Medyan derinlik (km)",
        "merkez_enlem": "Merkez enlem", "merkez_boylam": "Merkez boylam"})
    st.dataframe(tablo(summary, {"Ort. büyüklük": 2, "En büyük": 1, "Ort. derinlik (km)": 1,
                                 "Medyan derinlik (km)": 1, "Merkez enlem": 2, "Merkez boylam": 2}),
                 hide_index=True, width="stretch", height=320)


# ------------------------------------------------------------------ K-Means
def tab_kmeans():
    """K-Means sonuçları ve yöntem notu."""
    with ders_notu("K-Means nasıl çalışır?"):
        st.markdown(
            "**K-Means**, veriyi önceden verilen **k** sayıda kümeye ayırır: her nokta en yakın merkeze atanır, "
            "merkezler kümelerinin ortalamasına taşınır ve bu iki adım merkezler sabitlenene kadar tekrarlanır "
            "(başlangıç **k-means++**, en iyisi seçilen `n_init = 10` deneme). Amaç küme içi kareler toplamını "
            "(**SSE**) en küçük yapmaktır; bu yüzden kümeleri **yuvarlak ve benzer büyüklükte** varsayar, uzun fay "
            "hatlarını parçalara böler ve **gürültü kavramı yoktur**. Öklid uzaklığı kullandığı için konumlar önce "
            "km cinsinden düzleme çevrildi (1° boylam Türkiye'de ~85 km, 1° enlem ~111 km)."
        )

    metrik_satiri(k, 0.0, q_km, k_etiket="Küme sayısı (k)",
                  gurultu_help="K-Means her noktayı mutlaka bir kümeye atar; gürültü kavramı yoktur.")
    # K-Means'te gürültü olmadığı için gri kümeler yanıltıcı olur: tüm kümeler renkli
    fig, _ = cluster_map(data, lab_km, names_km, True, tema=t.ad)
    chart(fig)
    st.caption("K-Means'te gürültü olmadığı için tüm kümeler renklendirildi (8 renk tekrar eder; açıklamada en büyük "
               "8 küme var, diğerlerinin adı üzerine gelince görünür). K-Means alanı **Voronoi hücrelerine** böler: "
               "bir fay hattını birkaç parçaya bölebilir, denizdeki seyrek depremleri bile en yakın merkeze bağlar.")


# ------------------------------------------------------------------ Karşılaştırma
def tab_karsilastirma():
    """İki yöntemin ölçütleri ve yan yana haritaları."""
    with ders_notu("Küme kalitesi nasıl ölçülür?"):
        st.markdown(
            "Etiketsiz veride doğru cevap bilinmediği için kümeler **iç ölçütlerle** değerlendirilir: "
            "kümeler kendi içinde sıkı, birbirinden ayrık mı?\n\n"
            "**Silhouette katsayısı** (her nokta için hesaplanıp ortalaması alınır):"
        )
        st.latex(r"s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}")
        st.markdown(
            "- a(i): noktanın **kendi kümesindeki** noktalara ortalama uzaklığı (küçük olmalı),\n"
            "- b(i): noktanın **en yakın diğer kümedeki** noktalara ortalama uzaklığı (büyük olmalı).\n\n"
            "s(i) −1 ile 1 arasındadır: 1'e yakın = doğru kümede, 0 civarı = iki kümenin sınırında, "
            "negatif = yanlış kümede.\n\n**Davies-Bouldin indeksi** (düşük olması iyi):"
        )
        st.latex(r"DB = \frac{1}{k}\sum_{i=1}^{k} \max_{j \ne i} \frac{\sigma_i + \sigma_j}{d(c_i, c_j)}")
        st.markdown(
            "- σᵢ: i. kümedeki noktaların merkeze ortalama uzaklığı (küme ne kadar dağınık),\n"
            "- d(cᵢ, cⱼ): iki küme merkezi arasındaki uzaklık.\n\n"
            "Her küme için ona en çok benzeyen (en kötü) komşu küme alınır ve ortalanır.\n\n"
            "**Dikkat:** İki ölçüt de kümeleri *merkez etrafında toplanmış* kabul eder. DBSCAN'in uzun, kıvrımlı "
            "kümeleri bu ölçütlerde doğal olarak düşük puan alır. Hesaplarda DBSCAN'in gürültü noktaları dahil "
            "edilmedi; büyük veride hız için 6.000 noktalık örneklem kullanıldı."
        )
    comp = pd.DataFrame({
        "Ölçüt": ["Küme sayısı", "Gürültü olarak ayrılan", "Silhouette (yüksek iyi)", "Davies-Bouldin (düşük iyi)",
                  "Küme şekli varsayımı", "Önceden küme sayısı gerekir mi?", "Aykırı noktalar"],
        "DBSCAN": [str(n_db), yuzde((lab_db == -1).mean()), sayi(q_db["silhouette"], 2),
                   sayi(q_db["davies_bouldin"], 2), "Serbest (uzun, ince, kıvrımlı olabilir)", "Hayır",
                   "Gürültü olarak ayrılır"],
        "K-Means": [str(k), "%0", sayi(q_km["silhouette"], 2), sayi(q_km["davies_bouldin"], 2),
                    "Yuvarlak / dışbükey", "Evet (k)", "Bir kümeye zorla atanır"],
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
        chart(cluster_map(data, lab_db, names_db, color_all, light=True, tema=t.ad)[0], key="cmp_db")
    with b:
        st.markdown("**K-Means**")
        chart(cluster_map(data, lab_km, names_km, True, light=True, tema=t.ad)[0], key="cmp_km")


# ------------------------------------------------------------------ eps seçimi
def tab_eps():
    """k-mesafe grafiğiyle eps seçimi."""
    st.markdown(
        f"Her deprem için **{min_samples}. en yakın komşusuna** olan mesafe hesaplanıp küçükten büyüğe sıralanır. "
        "Eğrinin dirsek yaptığı (aniden dikleştiği) nokta, yoğun bölgelerle seyrek bölgeleri ayıran mesafedir ve "
        "eps için iyi bir başlangıç değeridir (Ester vd. 1996'da önerilen yöntem)."
    )

    @st.cache_data(show_spinner="Komşu mesafeleri hesaplanıyor...")
    def kd(data, k):
        return k_distance(data, k)

    dist = kd(data, min_samples)
    step = max(1, len(dist) // 2000)          # sıralı eğri: ~2000 nokta şekli birebir korur
    idx = np.unique(np.r_[np.arange(0, len(dist), step), len(dist) - 1])
    kdf = pd.DataFrame({"Sıra": idx, "Mesafe (km)": dist[idx]})
    fig = px.line(kdf, x="Sıra", y="Mesafe (km)", color_discrete_sequence=[PALETTE[0]])
    fig.add_hline(y=eps, line_dash="dot", line_color=t.text2, annotation_text=f"seçili eps = {eps} km")
    fig.update_yaxes(range=[0, min(150, float(np.percentile(dist, 99)))])
    fig.update_xaxes(title="Depremler (komşu mesafesine göre sıralı)")
    chart(style(fig, 380, legend=False))
    core, border, noise = nokta_turleri(data, eps, min_samples, lab_db)
    st.caption(f"Seçili eps = {eps} km ve min_samples = {min_samples} ile depremlerin {yuzde(core / len(data))} "
               f"kadarı çekirdek, {yuzde(border / len(data))} kadarı sınır noktası, {yuzde(noise / len(data))} "
               "kadarı gürültü.")


# on_change="rerun": yalnızca açık sekmenin içeriği çizilir (önceden 4 harita birden, ~4 MB gidiyordu)
tab1, tab2, tab3, tab4 = st.tabs(["DBSCAN", "K-Means", "Karşılaştırma", "eps nasıl seçilir?"],
                                 on_change="rerun", key="kumeleme_sekme")
for tab, render in [(tab1, tab_dbscan), (tab2, tab_kmeans), (tab3, tab_karsilastirma), (tab4, tab_eps)]:
    if tab.open:
        with tab:
            render()
