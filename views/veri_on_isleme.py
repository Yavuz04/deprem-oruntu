import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as C
from src.ui import PALETTE, T, chart, ders_notu, load_all, page_header, sayi, style, tablo, tam, yuzde

df, ms, meta, pre_mc = load_all()
t = T()   # oturumun teması (koyu / açık)


@st.cache_data(show_spinner=False)
def kaynak_katalog_ozeti() -> tuple[int, int]:
    """Hazır birleşik katalogdaki kayıt sayısı ve M < 3,0 olanların sayısı (katalog M ≥ 3 ile süzülü geliyor)."""
    m = pd.read_parquet(C.DEFAULT_RAW, columns=["magnitude"])["magnitude"]
    return len(m), int((m < 3.0).sum())

page_header("Veri ve Ön İşleme", "Analiz · Hazırlık", meta)
KATALOG_URL = "https://github.com/Ayberkrk/turkiye-deprem-verisi"
intro = (
    "Verinin büyük kısmı, USGS, EMSC ve ISC kayıtlarının birleştirilip tekrarlardan arındırıldığı hazır bir "
    f"**Türkiye kataloğundan** geliyor (kaynak: [Ayberkrk/turkiye-deprem-verisi]({KATALOG_URL})). Bu kataloğun "
    "bittiği tarih ile AFAD arşivinin başladığı tarih arasındaki boşluk **EMSC**'den dolduruluyor; **AFAD** ise "
    "yalnızca son dönemi ekliyor. Hangi parçanın hangi tarihleri kapsadığı yukarıdaki *Veri* etiketinde yazıyor."
)
if meta.get("mod") == "canli":
    intro += " Son dönem AFAD'dan canlı güncelleniyor ve veri her güncellemede aşağıdaki adımlardan yeniden geçiriliyor."
st.markdown(intro + " Her adımın kaç kaydı etkilediği tabloda görülüyor.")

ders_notu("Veri ön işleme ve KDD süreci", """
Veri madenciliğinde (KDD: *Knowledge Discovery in Databases*) model kurmadan önce veri dört ana adımdan geçer.
Bu projede her adımın karşılığı:

| KDD adımı | Ne demek? | Bu projede |
|---|---|---|
| **Veri bütünleştirme** | Farklı kaynaklardaki verinin tek tabloda birleştirilmesi | Hazır birleşik katalog (USGS + EMSC + ISC) alındı, üzerine EMSC (boşluk dönemi) ve AFAD (son dönem) verisi ortak şemaya çevrilip eklendi |
| **Veri temizleme** | Eksik, hatalı, tekrarlı ve aykırı kayıtların ayıklanması | Boş koordinat/büyüklük, aynı kimlik, *yakın tekrar* (aynı deprem iki kurumdan), 200 km'den derin kayıtlar |
| **Veri indirgeme** | Analizle ilgisiz ya da güvenilmez kısmın çıkarılması | Türkiye kutusu dışı kayıtlar ve Mc altındaki küçük depremler |
| **Veri dönüştürme** | Yeni öznitelik türetme, ayrıklaştırma (sürekliyi kategoriye çevirme) | Derinlik ve büyüklük sınıfları, mevsim, gün dilimi, dönem; konumlar km düzlemine çevrildi |

**Neden ayrıklaştırma?** Birliktelik kuralları (FP-Growth) sayılarla değil *öğelerle* çalışır.
Bu yüzden "derinlik = 37,4 km" gibi sürekli bir değer "Derinlik = Orta (20-40 km)" öğesine çevrildi.

**Yakın tekrar nasıl bulunuyor?** Zamana göre sıralı listede her kayıt sonraki 3 kayıtla karşılaştırılır;
10 saniye, 15 km ve 0,5 büyüklük içinde kalan iki kayıt aynı depremin iki farklı kurumdan gelen kaydı sayılır.
""")

steps = pd.DataFrame(meta["adimlar"])
st.dataframe(tablo(steps.rename(columns={"adım": "Adım", "açıklama": "Açıklama", "önce": "Önce",
                                         "sonra": "Sonra", "silinen": "Silinen"})),
             hide_index=True, width="stretch",
             column_config={"Adım": st.column_config.TextColumn(width="small"),
                            "Açıklama": st.column_config.TextColumn(width="large")})
fig = px.bar(steps, y="adım", x="sonra", orientation="h", text="sonra",
             labels={"adım": "", "sonra": "Kalan kayıt"}, color_discrete_sequence=[PALETTE[0]])
fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                  hovertemplate="%{y}: %{x:,} kayıt kaldı<extra></extra>")
fig.update_yaxes(autorange="reversed")
fig.update_xaxes(range=[0, steps["sonra"].max() * 1.15])
chart(style(fig, 260, legend=False))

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
fig.add_scatter(x=fit_x, y=10 ** (a - b * fit_x), name=f"Gutenberg-Richter uyumu (b = {sayi(b, 2)})",
                mode="lines", line=dict(color=t.ink, width=2, dash="dash"))
fig.add_vline(x=mc, line_color=t.text2, line_dash="dot",
              annotation_text=f"Mc = {sayi(mc, 1)}", annotation_position="top right")
fig.update_yaxes(type="log", title="Deprem sayısı (log)")
fig.update_xaxes(title="Büyüklük")
chart(style(fig, 420))
n_kaynak, n_kaynak_alt3 = kaynak_katalog_ozeti()
st.markdown(
    f"- **Mc (tamamlanmışlık büyüklüğü):** Maksimum eğrilik yöntemiyle **{sayi(mc, 1)}** bulundu ve bu değerin "
    "altındaki depremler analizden çıkarıldı. Bu değer dikkatle yorumlanmalı: kaynak katalog zaten **M ≥ 3,0** ile "
    f"süzülmüş geliyor ({tam(n_kaynak)} kaydın yalnızca {tam(n_kaynak_alt3)} tanesi 3,0'ın altında), "
    f"Mc = {sayi(mc, 1)} de bu kesimin hemen üstü. 1990'larda gerçek tamamlanmışlık muhtemelen daha yüksekti "
    "(~3,5–3,6); o dönemin deprem sayıları bu yüzden dikkatle yorumlanmalı.\n"
    f"- **b-değeri:** Aki-Utsu en çok olabilirlik yöntemiyle **{sayi(b, 3)} ± {sayi(meta['b_hata'], 3)}**. Tektonik "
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
    chart(style(fig, 320, legend=False))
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
    chart(style(fig, 320))
    st.caption(f"Depremlerin {yuzde(meta['sabit_derinlik_orani'])} kadarı tam 0, 5, 10 veya 33 km'de. Bunlar "
               "gerçek ölçüm değil, derinliğin çözülemediği durumlarda kurumların atadığı varsayılan değerler. "
               "Bu yüzden bu depremler ayrı bir **Belirsiz (sabit derinlik)** sınıfına alındı ve birliktelik "
               "kurallarına derinlik öğesi olarak girmiyor.")

st.subheader("Türetilmiş öznitelikler")
st.markdown(
    "Ham sütunlardan (zaman, enlem, boylam, derinlik, büyüklük) aşağıdaki öznitelikler türetildi: "
    "**yıl, ay, saat (Türkiye saati), mevsim, gün dilimi, dönem, derinlik sınıfı, büyüklük sınıfı, "
    "bir önceki depremden geçen süre**. Artçı analizi sonrasında ana şoklara **artçı sınıfı** ve "
    "kümeleme sonrasında **bölge** eklendi."
)
COLS = {"time_utc": "Zaman (TSİ)", "latitude": "Enlem", "longitude": "Boylam", "depth_km": "Derinlik (km)",
        "magnitude": "Büyüklük", "mag_group": "Büyüklük türü", "mevsim": "Mevsim", "gun_dilimi": "Gün dilimi",
        "donem": "Dönem", "derinlik_sinifi": "Derinlik sınıfı", "buyukluk_sinifi": "Büyüklük sınıfı",
        "olay_turu": "Olay türü"}


def turkce_tablo(d: pd.DataFrame) -> pd.DataFrame:
    d = d[list(COLS)].rename(columns=COLS)
    d["Zaman (TSİ)"] = d["Zaman (TSİ)"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M:%S")
    return d


st.caption("En yeni 200 deprem (tamamı aşağıdaki düğmeyle indirilebilir):")
st.dataframe(tablo(turkce_tablo(df.tail(200).iloc[::-1]), {"Enlem": 4, "Boylam": 4, "Derinlik (km)": 1,
                                                          "Büyüklük": 1}),
             hide_index=True, width="stretch", height=300)
# CSV yalnızca düğmeye basılınca üretilir (önceden her sayfa açılışında ~50 bin satır CSV'ye çevriliyordu).
# Türkçe Excel'in doğru açması için ; ayraç, ondalık virgül ve UTF-8 BOM kullanılır.
st.download_button("Temizlenmiş veriyi CSV olarak indir",
                   lambda: turkce_tablo(df).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   file_name="temiz_deprem_katalogu.csv", mime="text/csv", on_click="ignore",
                   icon=":material/download:")
