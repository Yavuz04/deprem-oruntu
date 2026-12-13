import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.decluster import aftershocks_by_mag, gk_window
from src.geo import haversine_km, nearest_place
from src.ui import PALETTE, T, chart, ders_notu, load_all, map_layout, page_header, sayi, style, tablo, tam

df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)

page_header("Artçı Analizi: Zamandaki Örüntüler", "Analiz 2 · Artçılar", meta)
st.markdown(
    "Depremler zamanda bağımsız değildir: büyük bir depremden sonra aynı bölgede çok sayıda artçı gelir. "
    "**Gardner-Knopoff (1974)** yöntemiyle her deprem *ana şok*, *artçı* veya *öncü* olarak etiketlendi: "
    "her ana şokun büyüklüğüne bağlı bir mesafe ve süre penceresi var, bu pencereye düşen küçük depremler o "
    "ana şokun dizisine atanıyor."
)

ders_notu("Artçıları ayırmak neden bir ön işleme adımı?", """
Kümeleme ve birliktelik kuralı gibi yöntemler, kayıtların birbirinden **bağımsız** olduğunu varsayar. Deprem
kataloğunda bu varsayım bozuktur: M7,8'lik tek bir depremin ardından aynı bölgede yüzlerce artçı gelir.
Ayıklanmazsa:

- **Kümeleme** fay zonlarını değil, büyük depremlerin artçı *bulutlarını* küme olarak bulur,
- **Birliktelik kuralları** tek bir olayın yüzlerce kopyasından "sık örüntü" çıkarır (destek şişer).

Bu yüzden veri madenciliği adımlarından önce katalog **ana şoklara indirgenir** (sismolojide *declustering*).
Gardner-Knopoff yöntemi her depreme büyüklüğüne bağlı bir **zaman-mesafe penceresi** tanır; büyükten küçüğe
gidilerek bir depremin penceresine düşen daha küçük depremler onun *artçısı* (önceyse *öncüsü*) olarak
etiketlenir. Pencere boyutları aşağıdaki tabloda. Öncüler için süre penceresi en fazla **30 gün**: tam
pencere geriye doğru uygulanınca (M7+'da ~950 gün) yıllar önceki bağımsız depremler de öncü sayılırdı.
""")

with st.expander("Gardner-Knopoff pencere boyutları"):
    mm = np.arange(3.5, 8.01, 0.5)
    L, T = gk_window(mm)
    st.dataframe(tablo(pd.DataFrame({"Büyüklük": mm, "Mesafe penceresi (km)": L.round(0),
                                     "Süre penceresi (gün)": T.round(0)}),
                       {"Büyüklük": 1, "Mesafe penceresi (km)": 0, "Süre penceresi (gün)": 0}), hide_index=True)
    st.caption("Yöntem depremi tek bir nokta kabul eder. M7+ depremlerde fay kırığı yüzlerce km olabildiği için "
               "artçıların bir kısmı pencerenin dışında kalabilir. Aşağıdaki incelemede 'Özel pencere' ile bu "
               "düzeltilebilir.")

# ------------------------------------------------------------------ Ana şok inceleme
st.header("Bir depremi incele")
cands = ms[ms["magnitude"] >= 5.5].sort_values("magnitude", ascending=False).copy()
cands["etiket"] = cands.apply(lambda r: f"{r.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y} · M{sayi(r.magnitude, 1)} · "
                                        f"{nearest_place(r.latitude, r.longitude)} yakını", axis=1)
c1, c2 = st.columns([2, 2])
choice = c1.selectbox("Ana şok", cands["etiket"].tolist(), help="M ≥ 5,5 ana şoklar, büyükten küçüğe. "
                      "Listede yazarak arayabilirsin (ör. bir il adı).")
main = cands[cands["etiket"] == choice].iloc[0]
mode = c2.radio("Artçılar nasıl seçilsin?", ["Gardner-Knopoff dizisi", "Özel pencere"], horizontal=True)

L0, T0 = gk_window(main.magnitude)
if mode == "Gardner-Knopoff dizisi":
    seq = df[(df["dizi_id"] == main.dizi_id) & (df["olay_turu"] == "Artçı")].copy()
    radius, days = float(L0), float(T0)
else:
    c1, c2 = st.columns(2)
    radius = c1.slider("Yarıçap (km)", 10, 400, int(max(L0, 50)), 5)
    days = c2.slider("Süre (gün)", 7, 1500, int(min(T0, 365)), 1)
    after = df[(df["time_utc"] > main.time_utc) &
               (df["time_utc"] <= main.time_utc + pd.Timedelta(days=days))]
    seq = after[haversine_km(main.latitude, main.longitude, after["latitude"], after["longitude"]) <= radius].copy()

seq["gun"] = (seq["time_utc"] - main.time_utc).dt.total_seconds() / 86400
n = len(seq)
big_af = seq.loc[seq["magnitude"].idxmax()] if n else None

m1, m2, m3, m4 = st.columns(4)
m1.metric("Ana şok", f"M{sayi(main.magnitude, 1)}")
m2.metric("Artçı sayısı", tam(n))
m3.metric("En büyük artçı", f"M{sayi(big_af.magnitude, 1)}" if n else "–",
          help=(f"{big_af.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y %H:%M} (ana şoktan "
                f"{sayi(big_af.gun, 1)} gün sonra)") if n else None)
m4.metric("İlk 24 saatteki artçı", tam(int((seq["gun"] < 1).sum())) if n else "–",
          help="Ana şoktan sonraki ilk 24 saatte kaydedilen artçı sayısı.")

left, right = st.columns([3, 2])
with left:
    if n:
        s = seq.sort_values("gun", ascending=False)
        s["tarih"] = s["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M")
        s["log_gun"] = np.log10(s["gun"].clip(lower=0.01))
        fig = px.scatter_map(s, lat="latitude", lon="longitude", color="log_gun",
                             color_continuous_scale=t.seq[2:][::-1], size="magnitude", size_max=10,
                             hover_data={"tarih": True, "magnitude": ":.1f", "gun": ":.1f",
                                         "log_gun": False, "latitude": False, "longitude": False},
                             labels={"magnitude": "Büyüklük", "gun": "Ana şoktan sonra (gün)", "tarih": "Tarih"})
        ticks = [v for v in [-2, -1, 0, 1, 2, 3] if v <= s["log_gun"].max() + 0.5]
        fig.update_coloraxes(colorbar=dict(title="Gün", tickvals=ticks,
                                           ticktext=[f"{10 ** v:g}" for v in ticks]))
        fig.add_scattermap(lat=[main.latitude], lon=[main.longitude], mode="markers",
                           marker=dict(size=18, color=t.ink), name=f"Ana şok M{sayi(main.magnitude, 1)}",
                           hovertext=f"Ana şok · {main.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y} · "
                                     f"M{sayi(main.magnitude, 1)}", hoverinfo="text")
        fig.update_layout(legend=dict(x=0.01, y=0.01))
        chart(map_layout(fig, 480, zoom=6.2).update_layout(
            map_center={"lat": main.latitude, "lon": main.longitude}))
        st.caption("Belirgin renk: ana şoka zamanca yakın artçılar. Soluk renk: aylar sonraki artçılar. "
                   "Büyük tek renkli nokta ana şok.")
    else:
        st.info("Bu ana şokun M ≥ Mc artçısı bulunmuyor.")
with right:
    if n:
        n_gun = min(60, int(days))
        daily = seq[seq["gun"] < n_gun].groupby(np.floor(seq["gun"]).astype(int)).size()
        daily = daily.reindex(range(0, n_gun), fill_value=0)
        fig = px.bar(x=daily.index + 1, y=daily.values,
                     labels={"x": "Ana şoktan sonraki gün", "y": "Artçı sayısı"},
                     color_discrete_sequence=[PALETTE[0]], title=f"Günlük artçı sayısı (ilk {n_gun} gün)")
        fig.update_traces(hovertemplate="%{x}. gün: %{y} artçı<extra></extra>")
        chart(style(fig, 480, legend=False))
        gun = lambda k: int(daily.get(k - 1, 0))
        st.caption(f"1. gün {tam(gun(1))} artçı, 7. gün {tam(gun(7))}"
                   + (f", 30. gün {tam(gun(30))}" if n_gun >= 30 else "")
                   + ". Artçılar ilk günlerde yoğun, sonra hızla seyrekleşiyor.")

# ------------------------------------------------------------------ Genel örüntüler
st.header("Tüm katalogdaki genel örüntüler")
st.subheader("Büyük depremler daha çok artçı üretir")
g = aftershocks_by_mag(ms)
g["Büyüklük"] = [f"M{sayi(a, 1)}+" if a >= 7 else f"M{sayi(a, 1)}–{sayi(a + 0.4, 1)}" for a in g["alt"]]
c1, c2 = st.columns([3, 2])
with c1:
    fig = px.bar(g, x="Büyüklük", y="ortalama_artci", text=[sayi(v, 1) for v in g["ortalama_artci"]],
                 color_discrete_sequence=[PALETTE[0]], labels={"ortalama_artci": "Ortalama artçı sayısı (log)"})
    fig.update_traces(textposition="outside", cliponaxis=False, customdata=g["ana_sok"],
                      hovertemplate="%{x}: ortalama %{text} artçı · %{customdata} ana şok<extra></extra>")
    fig.update_yaxes(type="log")
    fig.update_xaxes(title="Ana şok büyüklüğü")
    fig.update_layout(title="Büyüklük aralığına göre ortalama artçı sayısı")
    chart(style(fig, 380, legend=False))
with c2:
    st.dataframe(tablo(g[["Büyüklük", "ana_sok", "ortalama_artci"]].rename(
        columns={"ana_sok": "Ana şok", "ortalama_artci": "Ort. artçı"}), {"Ana şok": 0, "Ort. artçı": 1}),
        hide_index=True, width="stretch", height=380)
st.caption(f"Her aralıktaki ana şokların ortalama artçı (M ≥ {sayi(meta['mc'], 1)}) sayısı. Büyüklük arttıkça "
           "ortalama artçı sayısı katlanarak büyüyor; bu yüzden dikey eksen logaritmik. En az 3 ana şoku olan "
           "aralıklar gösterildi.")

st.subheader("Artçıları çıkarmak katalogu nasıl değiştiriyor?")
y = df.groupby("yil").size().rename("Tüm depremler").to_frame()
y["Sadece ana şoklar"] = ms.groupby("yil").size()
y = y.reset_index().melt(id_vars="yil", var_name="Seri", value_name="Sayı")
fig = px.line(y, x="yil", y="Sayı", color="Seri", markers=True, color_discrete_sequence=PALETTE,
              labels={"yil": "Yıl", "Sayı": "Deprem sayısı"})
fig.update_traces(line_width=2, marker_size=8)
chart(style(fig, 340))
st.caption("Artçılar çıkarıldığında büyük deprem yıllarındaki (ör. 1999 Gölcük-Düzce, 2011 Van, 2023 "
           "Kahramanmaraş) zirveler büyük ölçüde kayboluyor. Bu yüzden kümeleme ve birliktelik kuralları ana şoklar üzerinde yapıldı.")
