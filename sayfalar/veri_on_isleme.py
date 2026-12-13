"""VERİ VE ÖN İŞLEME (ADIM 1): temizleme adımları, büyüklük histogramı ve Mc, sabitlenmiş derinlikler.

Hesaplar: analiz/on_isleme.py. Bu sayfa yalnızca sonuçları gösterir.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from arayuz.gorunum import chart, ders_notu, page_header, sayi, style, tablo, yuzde
from arayuz.tema import PALETTE, T
from arayuz.veri_yukleme import load_all


df, ms, meta, pre_mc = load_all()
t = T()   # oturumun teması (koyu / açık)


page_header("Veri ve Ön İşleme", "Analiz · Hazırlık", meta)
KATALOG_URL = "https://github.com/Ayberkrk/turkiye-deprem-verisi"
st.markdown(
    "Veri, USGS, EMSC ve ISC kayıtlarını birleştiren hazır bir **Türkiye deprem kataloğundan** "
    f"([kaynak]({KATALOG_URL})) geliyor; son dönem **AFAD**'dan ekleniyor. Ham veri modele girmeden önce aşağıdaki "
    "adımlardan geçiyor; tabloda her adımın kaç kaydı etkilediği görülüyor."
)

ders_notu("Veri ön işleme ve KDD süreci", """
Veri madenciliğinde (KDD: *Knowledge Discovery in Databases*) model kurmadan önce veri dört ana adımdan geçer.
Bu projede her adımın karşılığı:

| KDD adımı | Ne demek? | Bu projede |
|---|---|---|
| **Veri bütünleştirme** | Farklı kaynaklardaki verinin tek tabloda birleştirilmesi | Farklı kurumlardan (USGS, EMSC, ISC, AFAD) gelen kayıtlar ortak sütunlara çevrilip tek tabloda birleştirildi |
| **Veri temizleme** | Eksik, hatalı, tekrarlı ve aykırı kayıtların ayıklanması | Boş koordinat/büyüklük, aynı kimlik, *yakın tekrar* (aynı deprem iki kurumdan), 200 km'den derin kayıtlar |
| **Veri indirgeme** | Analizle ilgisiz ya da güvenilmez kısmın çıkarılması | Türkiye kutusu dışı kayıtlar ve Mc altındaki küçük depremler |
| **Veri dönüştürme** | Yeni öznitelik türetme, ayrıklaştırma (sürekliyi kategoriye çevirme) | Derinlik ve büyüklük sınıfları, mevsim, gün dilimi, dönem |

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

st.subheader("Büyüklük dağılımı ve tamamlanmışlık (Mc)")
mc = meta["mc"]
m = np.round(pre_mc["magnitude"].to_numpy(), 1)
bins = np.round(np.arange(m.min(), m.max() + 0.1, 0.1), 1)
counts = np.array([(m == x).sum() for x in bins])
fig = go.Figure()
fig.add_bar(x=bins, y=counts, marker_color=[PALETTE[0] if x >= mc - 1e-9 else t.text2 for x in bins],
            hovertemplate="M%{x:.1f}: %{y:,} deprem<extra></extra>")
fig.add_vline(x=mc - 0.05, line_color=t.text2, line_dash="dot",
              annotation_text=f"Mc = {sayi(mc, 1)}", annotation_position="top right")
fig.update_yaxes(type="log", title="Deprem sayısı (log)")
fig.update_xaxes(title="Büyüklük (0,1'lik aralıklar)")
chart(style(fig, 400, legend=False))
st.caption("Her çubuk o büyüklükteki deprem sayısı. Gri çubuklar Mc'nin altında kalıp analizden çıkarılan "
           "depremler. Büyük depremler küçüklerden katlanarak daha seyrek olduğu için dikey eksen logaritmik.")
st.markdown(
    f"**Mc (tamamlanmışlık büyüklüğü):** Ağın bütün depremleri kaçırmadan kaydedebildiği en küçük büyüklük. "
    "Histogramın tepe noktası (en çok depremin kaydedildiği büyüklük) bulunup üstüne 0,2 eklendi (maksimum "
    f"eğrilik yöntemi): **{sayi(mc, 1)}**. Bu değerin altındaki depremler analizden çıkarıldı."
)

st.subheader("Gizli eksik değer: sabitlenmiş derinlikler")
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
st.caption(f"Depremlerin {yuzde(meta['sabit_derinlik_orani'])} kadarı tam 0, 5, 10 veya 33 km'de. Bunlar gerçek "
           "ölçüm değil: derinlik hesaplanamayınca kurumların yazdığı varsayılan değerler, yani boş görünmeyen "
           "**gizli eksik değerler**. Bu depremler ayrı bir **Belirsiz (sabit derinlik)** sınıfına alındı ve "
           "birliktelik kurallarına derinlik öğesi olarak girmiyor.")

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


# CSV yalnızca düğmeye basılınca üretilir (önceden her sayfa açılışında ~50 bin satır CSV'ye çevriliyordu).
# Türkçe Excel'in doğru açması için ; ayraç, ondalık virgül ve UTF-8 BOM kullanılır.
st.download_button("Temizlenmiş veriyi CSV olarak indir",
                   lambda: turkce_tablo(df).to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   file_name="temiz_deprem_katalogu.csv", mime="text/csv", on_click="ignore",
                   icon=":material/download:")
