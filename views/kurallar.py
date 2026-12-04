import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocess import DEPTH_LABELS, MAG_LABELS
from src.rules import ATTRIBUTES, independence_check, mine_rules
from src.ui import SEQ_BLUE, load_all, source_note, style

df, ms, meta, _ = load_all()

st.title("3 · Birliktelik Kuralları")
source_note(meta)
st.markdown(
    "Her **ana şok** bir alışveriş sepeti gibi düşünüldü; sepetteki ürünler depremin özellikleri: "
    "`Bölge=Antalya`, `Derinlik=Derin (>40 km)`, `Büyüklük=M5-5.9`, `Artçı=Çok artçı (10+)` gibi. "
    "**FP-Growth** ile sık geçen özellik kümeleri bulundu, bunlardan **eğer → ise** kuralları çıkarıldı."
)
with st.expander("Destek, güven ve lift ne demek?"):
    st.markdown(
        "- **Destek:** Kuraldaki tüm özelliklerin birlikte görüldüğü ana şokların oranı.\n"
        "- **Güven:** *Eğer* kısmı doğru olduğunda *ise* kısmının da doğru olma oranı, P(ise | eğer).\n"
        "- **Lift:** Güvenin, *ise* kısmının genel sıklığına oranı. **Lift = 1** ise iki taraf bağımsızdır; "
        "**lift > 1** gerçek bir birlikteliğe işaret eder. Sık görülen özellikler (ör. M<4) yüksek güven "
        "üretir ama lift'leri 1'e yakındır, bu yüzden sıralama lift'e göre yapıldı."
    )

c1, c2 = st.columns([3, 2])
attrs = c1.multiselect("Kullanılacak öznitelikler", list(ATTRIBUTES), default=list(ATTRIBUTES),
                       format_func=lambda c: ATTRIBUTES[c])
target = c2.selectbox("Sağ tarafta (ise) olsun", ["Hepsi"] + [ATTRIBUTES[a] for a in attrs])
c1, c2, c3, c4, c5 = st.columns(5)
min_sup = c1.number_input("Min destek", 0.001, 0.5, 0.005, 0.001, format="%.3f")
min_conf = c2.slider("Min güven", 0.1, 1.0, 0.4, 0.05)
min_lift = c3.slider("Min lift", 1.0, 10.0, 1.3, 0.1)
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
    st.info(f"{n_freq} sık öğe kümesi bulundu ama bu eşiklerle kural çıkmadı. Eşikleri gevşetmeyi dene.")
    st.stop()

if target != "Hepsi":
    rules = rules[rules["consequents"].apply(lambda s: all(x.startswith(target + "=") for x in s))]
if prune and not rules.empty:
    keep = []
    for i, r in rules.iterrows():
        shorter = rules[(rules["consequents"] == r["consequents"]) &
                        (rules["antecedents"].apply(lambda a: a < r["antecedents"]))]
        keep.append(shorter.empty or r["lift"] > shorter["lift"].max() * 1.05)
    rules = rules[keep]

m1, m2, m3 = st.columns(3)
m1.metric("Ana şok (sepet)", f"{len(ms):,}".replace(",", "."))
m2.metric("Sık öğe kümesi", f"{n_freq:,}".replace(",", "."))
m3.metric("Gösterilen kural", len(rules))

if rules.empty:
    st.info("Bu filtrelerle kural kalmadı.")
    st.stop()

if True:
    show = rules[["eğer", "ise", "destek", "güven", "lift", "olay_sayısı"]].copy()
    st.dataframe(show, hide_index=True, use_container_width=True, height=420,
                 column_config={
                     "eğer": st.column_config.TextColumn("Eğer", width="large"),
                     "ise": st.column_config.TextColumn("İse", width="medium"),
                     "destek": st.column_config.NumberColumn("Destek", format="%.3f"),
                     "güven": st.column_config.ProgressColumn("Güven", min_value=0, max_value=1, format="%.2f"),
                     "lift": st.column_config.NumberColumn("Lift", format="%.2f"),
                     "olay_sayısı": st.column_config.NumberColumn("Olay"),
                 })
    st.download_button("Kuralları CSV olarak indir", show.to_csv(index=False).encode("utf-8"),
                       file_name="birliktelik_kurallari.csv", mime="text/csv")
if True:
    fig = px.scatter(rules, x="destek", y="güven", color="lift", color_continuous_scale=SEQ_BLUE[1:],
                     hover_data={"eğer": True, "ise": True, "lift": ":.2f", "destek": ":.3f", "güven": ":.2f"},
                     labels={"destek": "Destek", "güven": "Güven", "lift": "Lift"})
    fig.update_traces(marker=dict(size=10, line=dict(color="#ffffff", width=1)))
    fig.update_layout(title="Kurallar: destek – güven (renk: lift)")
    st.plotly_chart(style(fig, 400, legend=False), use_container_width=True)

# ------------------------------------------------------------------ Bağımsızlık testi
st.header("Bir ilişki gerçek mi? Ki-kare bağımsızlık testi")
st.markdown(
    "Kural madenciliği bir ilişkiyi *önerir*. İki özniteliğin gerçekten ilişkili olup olmadığını istatistiksel "
    "olarak sınamak için ki-kare testi uygulanabilir. **Cramér's V** ilişkinin gücünü gösterir "
    "(0 = ilişki yok, 1 = tam ilişki)."
)
opts = [a for a in ATTRIBUTES if a != "bolge"]
c1, c2 = st.columns(2)
a = c1.selectbox("Öznitelik A", opts, index=opts.index("mevsim"), format_func=lambda c: ATTRIBUTES[c])
b = c2.selectbox("Öznitelik B", opts, index=opts.index("buyukluk_sinifi"), format_func=lambda c: ATTRIBUTES[c])
if a == b:
    st.warning("İki farklı öznitelik seç.")
    st.stop()
res = independence_check(ms, a, b)
m1, m2, m3 = st.columns(3)
m1.metric("χ²", f"{res['chi2']:.1f}")
m2.metric("p-değeri", f"{res['p']:.3g}")
m3.metric("Cramér's V", f"{res['cramers_v']:.3f}")
if res["p"] < 0.05:
    st.success(f"p < 0.05: **{ATTRIBUTES[a]}** ile **{ATTRIBUTES[b]}** arasında istatistiksel olarak anlamlı bir "
               f"ilişki var (gücü: V = {res['cramers_v']:.2f}).", icon=":material/check_circle:")
else:
    st.info(f"p ≥ 0.05: **{ATTRIBUTES[a]}** ile **{ATTRIBUTES[b]}** arasında anlamlı bir ilişki bulunamadı. "
            "Bu tür bir kural çıksa bile tesadüf olarak yorumlanmalı.", icon=":material/info:")
tab = res["table"]
ORDERS = {"buyukluk_sinifi": MAG_LABELS, "derinlik_sinifi": DEPTH_LABELS,
          "mevsim": ["İlkbahar", "Yaz", "Sonbahar", "Kış"],
          "artci_sinifi": ["Artçı yok", "Az artçı (1-9)", "Çok artçı (10+)"],
          "gun_dilimi": ["Gece (00-06)", "Sabah (06-12)", "Öğleden sonra (12-18)", "Akşam (18-24)"]}
if a in ORDERS:
    tab = tab.reindex([x for x in ORDERS[a] if x in tab.index])
if b in ORDERS:
    tab = tab[[x for x in ORDERS[b] if x in tab.columns]]
pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
fig = px.imshow(pct, text_auto=".1f", color_continuous_scale=SEQ_BLUE, aspect="auto",
                labels={"x": ATTRIBUTES[b], "y": ATTRIBUTES[a], "color": "Satır %"})
fig.update_layout(title=f"Her {ATTRIBUTES[a].lower()} için {ATTRIBUTES[b].lower()} dağılımı (satır yüzdesi)")
st.plotly_chart(style(fig, 360, legend=False), use_container_width=True)
