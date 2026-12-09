import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.decluster import fit_omori, gk_window, omori_rate, productivity_fit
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
max_af = seq["magnitude"].max() if n else np.nan
fit = fit_omori(seq["gun"].to_numpy(), t_start=0.01, t_end=days) if n else {"ok": False}

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Artçı sayısı", tam(n))
m2.metric("En büyük artçı", f"M{sayi(max_af, 1)}" if n else "–")
m3.metric("Båth farkı (ΔM)", sayi(main.magnitude - max_af, 1) if n else "–",
          help="Ana şok ile en büyük artçı arasındaki fark. Båth yasasına göre ortalama ~1,2.")
m4.metric("Omori p", sayi(fit["p"], 2) if fit.get("ok") else "–",
          help="Artçı sayısının azalma hızı. Literatürde genellikle 0,9–1,5.")
m5.metric("Omori c (gün)", sayi(fit["c"], 3) if fit.get("ok") else "–",
          help="Ana şoktan hemen sonraki kısa gecikme süresi (ilk saatlerdeki eksik kayıtları da yansıtır).")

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
        daily = seq[seq["gun"] <= 60].groupby(np.floor(seq["gun"]).astype(int)).size()
        daily = daily.reindex(range(0, min(61, int(days) + 1)), fill_value=0)
        fig = px.bar(x=daily.index, y=daily.values, labels={"x": "Ana şoktan sonraki gün", "y": "Artçı sayısı"},
                     color_discrete_sequence=[PALETTE[0]], title="İlk 60 gün, günlük artçı sayısı")
        chart(style(fig, 250, legend=False))
    if fit.get("ok"):
        edges = np.logspace(np.log10(0.01), np.log10(days), 25)
        cnt, _ = np.histogram(seq["gun"], edges)
        mid = np.sqrt(edges[:-1] * edges[1:])
        rate = cnt / np.diff(edges)
        ok = cnt > 0
        fig = go.Figure()
        fig.add_scatter(x=mid[ok], y=rate[ok], mode="markers", name="Gözlenen",
                        marker=dict(color=PALETTE[0], size=8))
        tt = np.logspace(np.log10(0.01), np.log10(days), 100)
        fig.add_scatter(x=tt, y=omori_rate(tt, fit["K"], fit["c"], fit["p"]), mode="lines",
                        name=f"Omori uyumu (p = {sayi(fit['p'], 2)})", line=dict(color=PALETTE[1], width=2))
        fig.update_xaxes(type="log", title="Ana şoktan sonraki süre (gün, log)")
        fig.update_yaxes(type="log", title="Artçı / gün (log)")
        fig.update_layout(title="Omori yasası: n(t) = K / (t + c)^p")
        chart(style(fig, 300))
    elif n:
        st.caption("Omori uyumu için en az 20 artçı gerekiyor.")

# ------------------------------------------------------------------ Genel örüntüler
st.header("Tüm katalogdaki genel örüntüler")
c1, c2 = st.columns(2)
with c1:
    g, a, alpha = productivity_fit(ms)
    fig = go.Figure()
    fig.add_scatter(x=g["bin"] + 0.25, y=g["ortalama_artci"], mode="markers", name="Gözlenen ortalama",
                    marker=dict(color=PALETTE[0], size=10),
                    customdata=g["n"], hovertemplate="M %{x:.2f} · ort. %{y:.1f} artçı · %{customdata} ana şok")
    xx = np.linspace(3.5, 8, 50)
    fig.add_scatter(x=xx, y=10 ** (a + alpha * xx), mode="lines", name=f"log N = {sayi(a, 2)} + {sayi(alpha, 2)}·M",
                    line=dict(color=PALETTE[1], width=2))
    fig.update_yaxes(type="log", title="Ortalama artçı sayısı (log)")
    fig.update_xaxes(title="Ana şok büyüklüğü")
    fig.update_layout(title="Üretkenlik: büyüklük arttıkça artçı sayısı")
    chart(style(fig, 380))
    st.markdown(f"Büyüklükteki **1 birimlik artış**, ortalama artçı sayısını yaklaşık **{sayi(10 ** alpha, 0)} katına** "
                f"çıkarıyor (α = {sayi(alpha, 2)}). Literatürde α genellikle 0,8–1,0 aralığında raporlanır.")
with c2:
    b5 = ms[(ms["magnitude"] >= 5.0) & (ms["artci_sayisi"] > 0)]
    fig = px.histogram(b5, x="bath_farki", nbins=20, color_discrete_sequence=[PALETTE[0]],
                       labels={"bath_farki": "ΔM = ana şok − en büyük artçı"})
    ymax = np.histogram(b5["bath_farki"], bins=20)[0].max() * 1.1
    fig.update_traces(showlegend=False)
    fig.add_scatter(x=[b5["bath_farki"].mean()] * 2, y=[0, ymax], mode="lines",
                    line=dict(color=PALETTE[1], width=2), name=f"Bu verinin ortalaması: {sayi(b5['bath_farki'].mean(), 2)}")
    fig.add_scatter(x=[1.2, 1.2], y=[0, ymax], mode="lines", line=dict(color=t.ink, width=2, dash="dot"),
                    name="Båth yasası: 1,2")
    fig.update_yaxes(title="Ana şok sayısı")
    fig.update_layout(title="Båth yasası (M ≥ 5 ana şoklar)", bargap=0.05)
    chart(style(fig, 380))
    st.markdown(f"M ≥ 5 olan {len(b5)} ana şokta en büyük artçı, ana şoktan ortalama **{sayi(b5['bath_farki'].mean(), 2)}** "
                f"birim küçük. Küçük ana şoklar dahil edilmedi: M3,5'lik bir ana şokun artçıları Mc = {sayi(meta['mc'], 1)} "
                f"sınırı nedeniyle en fazla {sayi(3.5 - meta['mc'], 1)} küçük olabilir ve bu, ortalamayı yapay olarak düşürür.")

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
