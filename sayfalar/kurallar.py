"""BİRLİKTELİK KURALLARI (ADIM 4 · FP-GROWTH): ana şok özellikleri arasında "eğer → ise" kuralları.

Hesaplar: analiz/kurallar.py. Sayfanın akışı:
  1. Kullanıcı öznitelikleri ve eşikleri (destek, güven, lift) seçer
  2. mine_rules() FP-Growth ile kuralları bulur, tablo ve grafik gösterilir
  3. Kontrol: mevsim / gün dilimi büyüklüğü etkiliyor mu? (çubuk grafik)
"""
import plotly.express as px
import streamlit as st

from analiz.kurallar import ATTRIBUTES, drop_redundant, mine_rules, rule_measures, share_by_group
from analiz.on_isleme import FIXED_DEPTH_LABEL
from arayuz.gorunum import chart, ders_notu, page_header, sayi, style, tablo, tam, yuzde
from arayuz.tema import PALETTE, T
from arayuz.veri_yukleme import load_all


df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)

page_header("Birliktelik Kuralları", "Analiz 3 · FP-Growth", meta)
st.markdown(
    "Her **ana şok** bir alışveriş sepeti gibi düşünüldü; sepetteki ürünler depremin özellikleri: "
    "`Bölge=Antalya`, `Derinlik=Derin (>40 km)`, `Büyüklük=M5-5.9`, `Artçı=Çok artçı (10+)` gibi. "
    "**FP-Growth** ile sık geçen özellik kümeleri bulundu, bunlardan **eğer → ise** kuralları çıkarıldı."
)


with ders_notu("Destek, güven, lift ve FP-Growth"):
    st.markdown("Bir **X → Y** kuralı (\"eğer X ise Y\") üç ölçüyle değerlendirilir. N toplam sepet (ana şok) sayısı:")
    st.latex(r"\text{destek}(X \rightarrow Y) = \frac{\text{sayı}(X \cup Y)}{N} \qquad "
             r"\text{güven}(X \rightarrow Y) = \frac{\text{destek}(X \cup Y)}{\text{destek}(X)} = P(Y \mid X)")
    st.latex(r"\text{lift}(X \rightarrow Y) = \frac{\text{güven}(X \rightarrow Y)}{\text{destek}(Y)} = "
             r"\frac{P(Y \mid X)}{P(Y)}")
    st.markdown(
        "- **Destek:** kural ne kadar *yaygın*? Çok düşük destekli kurallar tesadüf olabilir.\n"
        "- **Güven:** X görüldüğünde Y'nin de görülme oranı.\n"
        "- **Lift:** X'i bilmek Y'nin olasılığını kaç kat artırıyor? **Lift = 1** → bağımsız, **lift > 1** → "
        "pozitif birliktelik, **lift < 1** → negatif. Sık görülen öğeler (ör. M<4, depremlerin %80'i) her kuralda "
        "yüksek güven üretir ama lift'leri 1'e yakındır. Bu yüzden kurallar **lift'e göre** sıralandı."
    )
    # Veriden elle hesaplanmış bir örnek kural (analiz/kurallar.py: rule_measures)
    r = rule_measures(ms, "buyukluk_sinifi", "M5-5.9", "artci_sinifi", "Çok artçı (10+)")
    N, nA, nB, nAB = r["n"], r["n_a"], r["n_b"], r["n_ab"]
    if nA and nB:
        st.markdown(
            f"**Veriden örnek:** *Büyüklük = M5-5.9 → Artçı = Çok artçı (10+)*\n\n"
            f"- {tam(N)} ana şokun {tam(nA)} tanesi M5-5.9, {tam(nB)} tanesinin 10'dan fazla artçısı var, "
            f"{tam(nAB)} tanesinde ikisi birden var.\n"
            f"- destek = {tam(nAB)} / {tam(N)} = **{sayi(nAB / N, 4)}**\n"
            f"- güven = {tam(nAB)} / {tam(nA)} = **{sayi(nAB / nA, 2)}**\n"
            f"- lift = {sayi(nAB / nA, 2)} / ({tam(nB)} / {tam(N)}) = **{sayi((nAB / nA) / (nB / N), 1)}** → "
            f"M5-5.9'luk bir ana şokun çok artçı üretme olasılığı, genel ortalamanın yaklaşık "
            f"{sayi((nAB / nA) / (nB / N), 0)} katı."
        )
    st.markdown(
        "**Sık öğe kümeleri nasıl bulunur?**\n\n"
        "| | Apriori | FP-Growth (burada kullanılan) |\n|---|---|---|\n"
        "| Yaklaşım | Aday üret ve say: 1'li, 2'li, 3'lü... kümeler seviye seviye | Veriyi bir **FP-ağacına** "
        "sıkıştır, ağaçtan doğrudan çıkar |\n"
        "| Veri tabanı taraması | Her seviye için bir tarama | Yalnızca **2 tarama** |\n"
        "| Aday küme üretimi | Çok sayıda aday (pahalı) | Aday üretmez |\n"
        "| Ortak ilke | **Apriori özelliği:** sık bir kümenin tüm alt kümeleri de sıktır; seyrek bir kümenin "
        "üst kümeleri incelenmez | Aynı ilke ağaç üzerinde uygulanır |\n\n"
        "Her iki yöntem de **aynı sonucu** verir; FP-Growth büyük veride daha hızlıdır. Önce *en az destek* "
        "eşiğini geçen sık öğe kümeleri bulunur, sonra bunlardan *en az güven* eşiğini geçen kurallar üretilir.\n\n"
        "**Bu projede:** Sürekli değişkenler (derinlik, büyüklük) önce sınıflara ayrıldı, her ana şok "
        "\"Bölge=…, Derinlik=…, Büyüklük=…\" öğelerinden oluşan bir sepete çevrildi (*one-hot* kodlama) ve "
        "`mlxtend` kütüphanesinin FP-Growth uygulaması kullanıldı."
    )

c1, c2 = st.columns([3, 2])
# Mevsim ve gün dilimi varsayılan olarak kapalı: sayfanın sonundaki karşılaştırma bunların büyüklükle ilişkisiz
# olduğunu gösteriyor, tabloda varsayılan olarak görünmeleri bununla çelişirdi. İstenirse elle eklenebilir.
attrs = c1.multiselect("Kullanılacak öznitelikler", list(ATTRIBUTES),
                       default=[a for a in ATTRIBUTES if a not in ("mevsim", "gun_dilimi")],
                       format_func=lambda c: ATTRIBUTES[c], placeholder="Öznitelik seç",
                       help="Sepetlere hangi özelliklerin gireceği. En az iki tane seçilmeli. Mevsim ve gün dilimi "
                            "varsayılan olarak kapalı (sayfa sonundaki karşılaştırmaya göre büyüklükle ilişkisizler) ama eklenebilir. "
                            f"Derinliği '{FIXED_DEPTH_LABEL}' olan ana şoklarda derinlik sepete girmez.")
target = c2.selectbox("Sağ tarafta (ise) olsun", ["Hepsi"] + [ATTRIBUTES[a] for a in attrs],
                      help="Örneğin yalnızca artçı sayısını açıklayan kuralları görmek için 'Artçı' seç.")
c1, c2, c3, c4, c5 = st.columns(5)
min_sup = c1.number_input("En az destek", 0.001, 0.5, 0.005, 0.001, format="%.3f",
                          help="Kuralın geçtiği ana şokların oranı en az bu kadar olmalı (0,005 = binde 5).")
min_conf = c2.slider("En az güven", 0.1, 1.0, 0.4, 0.05, format="%.2f")
min_lift = c3.slider("En az lift", 1.0, 10.0, 1.3, 0.1, format="%.1f")
max_len = c4.slider("En fazla öğe", 2, 4, 3)
prune = c5.checkbox("Gereksiz kuralları gizle", value=True,
                    help="'Eğer' kısmına özellik eklemek lift'i %5'ten fazla artırmıyorsa, uzun kural gizlenir.")

if len(attrs) < 2:
    st.warning("En az iki öznitelik seç.")
    st.stop()


@st.cache_data(show_spinner="FP-Growth çalışıyor...")
def mine(ms, attrs, min_sup, min_conf, min_lift, max_len):
    return mine_rules(ms, list(attrs), min_sup, min_conf, min_lift, max_len)


rules, n_freq = mine(ms, tuple(attrs), min_sup, min_conf, min_lift, max_len)
if rules.empty:
    st.info(f"{tam(n_freq)} sık öğe kümesi bulundu ama bu eşiklerle kural çıkmadı. Eşikleri gevşetmeyi dene.")
    st.stop()

if target != "Hepsi":
    rules = rules[rules["consequents"].apply(lambda s: all(x.startswith(target + "=") for x in s))]
if prune and not rules.empty:
    rules = drop_redundant(rules)

m1, m2, m3 = st.columns(3)
m1.metric("Ana şok (sepet)", tam(len(ms)))
m2.metric("Sık öğe kümesi", tam(n_freq), help="En az destek eşiğini geçen öğe kümeleri.")
m3.metric("Gösterilen kural", len(rules))

if rules.empty:
    st.info("Bu filtrelerle kural kalmadı.")
    st.stop()

show = rules[["eğer", "ise", "destek", "güven", "lift", "olay_sayısı"]].rename(columns={
    "eğer": "Eğer", "ise": "İse", "destek": "Destek", "güven": "Güven", "lift": "Lift", "olay_sayısı": "Olay"})
st.caption("Sütun başlığına tıklayarak sıralayabilirsin. *Olay*: kuralın tamamının görüldüğü ana şok sayısı.")
st.dataframe(tablo(show, {"Destek": 3, "Güven": 2, "Lift": 2, "Olay": 0}), hide_index=True, width="stretch",
             height=420, column_config={"Eğer": st.column_config.TextColumn(width="large"),
                                        "İse": st.column_config.TextColumn(width="medium")})
st.download_button("Kuralları CSV olarak indir",
                   show.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   file_name="birliktelik_kurallari.csv", mime="text/csv", icon=":material/download:",
                   on_click="ignore")
fig = px.scatter(rules, x="destek", y="güven", color="lift", color_continuous_scale=t.seq[3:],
                 hover_data={"eğer": True, "ise": True, "lift": ":.2f", "destek": ":.3f", "güven": ":.2f"},
                 labels={"destek": "Destek", "güven": "Güven", "lift": "Lift", "eğer": "Eğer", "ise": "İse"})
fig.update_traces(marker=dict(size=10, line=dict(color=t.surface, width=2)))   # üst üste binenlerde zemin halkası
fig.update_layout(title="Kurallar: destek – güven (renk: lift)")
chart(style(fig, 400, legend=False))

# ------------------------------------------------------------------ Mevsim / gün dilimi karşılaştırması
st.header("Gece veya yazın daha büyük deprem olur mu?")
st.markdown(
    "Kural madenciliği bir ilişkiyi yalnızca *önerir*. Mevsim veya gün dilimi depremin büyüklüğünü gerçekten "
    "etkileseydi, bazı mevsimlerde (ya da saatlerde) büyük depremlerin payı belirgin biçimde yüksek olurdu. "
    "Aşağıda her grupta ana şokların **yüzde kaçının M ≥ 4** olduğu gösteriliyor; kesikli çizgi tüm ana şoklardaki oran."
)
genel = float((ms["magnitude"] >= 4).mean())
ORDERS = {"mevsim": ["İlkbahar", "Yaz", "Sonbahar", "Kış"],
          "gun_dilimi": ["Gece (00-06)", "Sabah (06-12)", "Öğleden sonra (12-18)", "Akşam (18-24)"]}
oranlar = {}
c1, c2 = st.columns(2)
for c, col, baslik in [(c1, "mevsim", "Mevsimlere göre"), (c2, "gun_dilimi", "Gün dilimlerine göre")]:
    g = share_by_group(ms, col).set_index("grup").reindex(ORDERS[col]).reset_index()
    oranlar[col] = g["oran"]
    fig = px.bar(g, x="grup", y=g["oran"] * 100, text=[yuzde(v, 1) for v in g["oran"]],
                 color_discrete_sequence=[PALETTE[0]], labels={"grup": "", "y": "M ≥ 4 olan ana şok (%)"})
    fig.update_traces(textposition="outside", cliponaxis=False, customdata=g["ana_sok"],
                      hovertemplate="%{x}: %{text} · %{customdata} ana şok<extra></extra>")
    fig.add_hline(y=genel * 100, line_dash="dash", line_color=t.text2,
                  annotation_text=f"Tümü: {yuzde(genel, 1)}", annotation_position="top left")
    fig.update_yaxes(range=[0, max(g["oran"].max(), genel) * 100 * 1.35])
    fig.update_layout(title=f"{baslik} M ≥ 4 ana şok oranı")
    with c:
        chart(style(fig, 340, legend=False))
mevsim, saat = oranlar["mevsim"], oranlar["gun_dilimi"]
st.markdown(
    f"Oran mevsimlere göre **{yuzde(mevsim.min(), 1)}–{yuzde(mevsim.max(), 1)}**, gün dilimlerine göre "
    f"**{yuzde(saat.min(), 1)}–{yuzde(saat.max(), 1)}** arasında; tüm ana şoklarda {yuzde(genel, 1)}. Çubuklar "
    "hemen hemen eşit: **mevsim ve gün dilimi depremin büyüklüğünü etkilemiyor.** Bu özniteliklerle çıkan "
    "kurallar tesadüfi olacağı için yukarıdaki tabloda varsayılan olarak kapalılar."
)
