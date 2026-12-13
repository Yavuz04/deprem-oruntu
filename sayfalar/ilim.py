"""İLİM: seçilen ilin merkezine 25/50/100 km'den yakın depremlerin özeti (?il=Bolu bağlantısıyla).

Hesaplar: analiz/ilim.py. Geçmiş verinin betimlemesidir, tahmin değildir.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analiz import ayarlar as C
from analiz.ilim import ILLER, alan_disina_tasiyor, bolge_dagilimi, daire, il_bul, yaricap_ici, yillik_sayilar
from analiz.kumeleme import NOISE
from arayuz.gorunum import (chart, kpi_cards, map_layout, page_header, panel_title, sayi, segment_bar, style, tablo,
                            tam)
from arayuz.tema import ACCENT, EVENT_COLORS, PALETTE, T
from arayuz.veri_yukleme import load_all
from veri_kaynaklari import afad


df, ms, meta, _ = load_all()
t = T()   # oturumun teması (koyu / açık)
MC = sayi(meta["mc"], 1)
YARICAPLAR = [25, 50, 100]
ZOOM = {25: 8.7, 50: 7.7, 100: 6.7}        # çember haritaya sığsın

page_header("İlim", "Takip · İl bazında özet", meta)
st.markdown("Bir il seç, il merkezinin çevresinde bugüne kadar kaydedilen depremlerin özetini gör. "
            "Sayfanın bağlantısı seçili ili içerir; paylaşınca aynı il açılır.")

# ---- Seçim: il URL'de durur (?il=Bolu), bağlantı paylaşılabilir
if "ilim_il" not in st.session_state:
    st.session_state["ilim_il"] = il_bul(st.query_params.get("il")) or "İstanbul"
with st.container(key="glass_ilim_secim"):
    c1, c2 = st.columns([2, 1.2], vertical_alignment="bottom")
    il = c1.selectbox("İl", ILLER, key="ilim_il")
    r = c2.segmented_control("Yarıçap", YARICAPLAR, default=50, required=True, key="ilim_r",
                             format_func=lambda v: f"{v} km")
st.query_params["il"] = il
lat0, lon0 = C.IL_MERKEZLERI[il]

simdi = pd.Timestamp.now(tz="UTC")
cevre = yaricap_ici(df, lat0, lon0, r)          # tüm depremler (artçılar dahil), M ≥ Mc
cevre_ana = yaricap_ici(ms, lat0, lon0, r)      # yalnızca ana şoklar
son_yil = cevre["time_utc"] >= simdi - pd.Timedelta(days=365)


# ---- 1. Özet kartları: son 24 saat / 7 gün AFAD'dan canlı, son 30 gün / 1 yıl katalogdan
@st.cache_data(ttl=120, show_spinner="AFAD'dan son depremler alınıyor...")
def afad_son_hafta():
    return afad.recent(168, 0)


def canli_sayilar() -> tuple[str, str, pd.DataFrame | None]:
    """(son 24 saat, son 7 gün, yarıçap içindeki son 7 gün depremleri). AFAD'a ulaşılamazsa metin döner."""
    if meta.get("mod") != "canli":         # yedek / çevrimdışı modda AFAD'ı bekletmeden atla
        return "veri alınamadı", "veri alınamadı", None
    try:
        ev = afad_son_hafta()
    except Exception:                       # AFAD hatası sayfayı düşürmesin
        return "veri alınamadı", "veri alınamadı", None
    if ev.empty:
        return "0", "0", ev
    ev = yaricap_ici(ev, lat0, lon0, r)
    gun = ev["time_utc"] >= simdi - pd.Timedelta(hours=24)
    return tam(int(gun.sum())), tam(len(ev)), ev


s24, s7, canli = canli_sayilar()
with st.container(key="glass_ilim_ozet"):
    panel_title(f"{il} çevresinde son depremler", f"İl merkezine {r} km'den yakın depremler")
    kpi_cards([
        ("sensors", "Son 24 saat · AFAD, tüm büyüklükler", s24),
        ("date_range", "Son 7 gün · AFAD, tüm büyüklükler", s7),
        ("calendar_month", f"Son 30 gün · katalog, M ≥ {MC}",
         tam(int((cevre["time_utc"] >= simdi - pd.Timedelta(days=30)).sum()))),
        ("event", f"Son 1 yıl · katalog, M ≥ {MC}", tam(int(son_yil.sum()))),
    ], yatay=True)
    notlar = []
    if canli is not None and not canli.empty:
        b = canli.loc[canli["magnitude"].idxmax()]
        notlar.append(f"Son 7 gündeki en büyük deprem M{sayi(b.magnitude, 1)} "
                      f"({b.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y %H:%M}, il merkezine "
                      f"{sayi(b.uzaklik_km, 0)} km).")
    elif canli is None:
        notlar.append("AFAD'a şu an ulaşılamıyor; canlı kartlar birkaç dakika sonra yeniden denenir.")
    son_olay = pd.Timestamp(meta["son_olay"])
    son_olay = son_olay.tz_localize("UTC") if son_olay.tzinfo is None else son_olay
    if simdi - son_olay > pd.Timedelta(days=3):
        notlar.append(f"Katalogdaki son deprem {son_olay.tz_convert('Europe/Istanbul'):%d.%m.%Y}; "
                      "katalog kartları o tarihe kadarki veriyi sayar.")
    notlar.append("AFAD kartları küçük depremleri de sayar, katalog kartları yalnızca analiz eşiğinin üstündekileri.")
    st.caption(" ".join(notlar))

# ---- 2. Harita + 3. "1990'dan beri bu bölgede"
ilk = pd.Timestamp(meta["ilk_olay"][:10])
yil_sayisi = max((pd.Timestamp(meta["son_olay"][:10]) - ilk).days / 365.25, 1)

left, right = st.columns([2.15, 1], gap="medium")
with left:
    with st.container(key="glass_ilim_harita"):
        panel_title(f"{il} · {r} km çevresindeki depremler",
                    "Son 1 yıldakiler renkli, öncekiler gri. Nokta boyutu büyüklüğü gösterir.")
        m = cevre[["time_utc", "latitude", "longitude", "magnitude", "depth_km", "uzaklik_km"]].copy()
        m["tarih"] = m["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y")
        m["px"] = 4 + (m["magnitude"] - meta["mc"]).clip(lower=0) * 3.5
        m["yeni"] = son_yil
        m = m.sort_values("magnitude", ascending=False)   # küçükler üstte: büyük nokta küçükleri örtmesin
        fig = go.Figure()
        cla, clo = daire(lat0, lon0, r)
        fig.add_scattermap(lat=cla, lon=clo, mode="lines", line=dict(color=t.text2, width=1.5),
                           hoverinfo="skip", showlegend=False)
        hover = ("%{customdata[0]} · M%{customdata[1]:.1f}<br>Derinlik %{customdata[2]:.0f} km · "
                 "il merkezine %{customdata[3]:.0f} km<extra></extra>")
        for ad, sec, renk, opak in [("Daha eski", ~m["yeni"], t.other, 0.45),
                                    ("Son 1 yıl", m["yeni"], ACCENT, 0.9)]:
            k = m[sec]
            fig.add_scattermap(lat=[None], lon=[None], mode="markers", name=ad,
                               marker=dict(size=10, color=renk))      # lejant işareti tam renkli
            fig.add_scattermap(lat=k["latitude"], lon=k["longitude"], mode="markers", showlegend=False,
                               marker=dict(size=k["px"], color=renk, opacity=opak),
                               customdata=k[["tarih", "magnitude", "depth_km", "uzaklik_km"]],
                               hovertemplate=hover)
        fig.add_scattermap(lat=[lat0], lon=[lon0], mode="markers", showlegend=False, hoverinfo="skip",
                           marker=dict(size=15, color=t.halo))
        fig.add_scattermap(lat=[lat0], lon=[lon0], mode="markers", showlegend=False,
                           marker=dict(size=10, color=t.ink), hovertext=f"{il} il merkezi", hoverinfo="text")
        fig = map_layout(fig, 480, zoom=ZOOM[r])
        fig.update_layout(map_center={"lat": lat0, "lon": lon0}, legend=dict(orientation="h", x=0.01, y=0.99))
        chart(fig, key="ilim_harita")
        if alan_disina_tasiyor(lat0, lon0, r):
            st.caption("Çemberin bir kısmı analiz kataloğunun kapsadığı alanın (enlem 35–43°, boylam 25–45,5°) "
                       "dışında kalıyor; o kısımdaki depremler katalogda yok.")

with right:
    with st.container(key="glass_ilim_gecmis"):
        panel_title(f"{ilk.year}'dan beri bu bölgede", "Artçılar dahil tüm depremler")
        n4, n5, n6 = (int((cevre["magnitude"] >= x).sum()) for x in (4, 5, 6))
        kpi_cards([
            ("earthquake", "M4 ve üstü deprem", tam(n4)),
            ("earthquake", "M5 ve üstü deprem", tam(n5)),
            ("earthquake", "M6 ve üstü deprem", tam(n6)),
            ("bar_chart", "Yılda ortalama M4+ deprem", sayi(n4 / yil_sayisi, 1)),
        ])
        if cevre.empty:
            st.caption(f"Bu yarıçapta M ≥ {MC} deprem kaydı yok.")

# ---- En büyük 5 deprem + deprem bölgeleri
c1, c2 = st.columns([1.35, 1], gap="medium")
with c1:
    with st.container(key="glass_ilim_enbuyuk", height="stretch"):
        panel_title("En büyük 5 deprem", f"İl merkezine {r} km'den yakın")
        if cevre.empty:
            st.caption("Bu yarıçapta deprem kaydı yok.")
        else:
            top = cevre.nlargest(5, "magnitude")
            tb = pd.DataFrame({
                "Tarih (TSİ)": top["time_utc"].dt.tz_convert("Europe/Istanbul").dt.strftime("%d.%m.%Y %H:%M"),
                "Büyüklük": top["magnitude"], "Derinlik (km)": top["depth_km"], "Uzaklık (km)": top["uzaklik_km"]})
            st.dataframe(tablo(tb, {"Büyüklük": 1, "Derinlik (km)": 1, "Uzaklık (km)": 0}), hide_index=True,
                         width="stretch")
            st.caption("Uzaklık: depremin merkez üssü ile il merkezi arasındaki mesafe.")

with c2:
    with st.container(key="glass_ilim_bolge", height="stretch"):
        panel_title("Hangi deprem bölgesinde?", "Yarıçap içindeki ana şokların DBSCAN bölgeleri")
        parcalar, daginik = bolge_dagilimi(cevre_ana)
        if not parcalar:
            st.markdown("**Bilinen yoğun deprem bölgelerinin dışında.**")
            st.caption(f"Yarıçap içindeki {tam(daginik)} ana şokun hiçbiri bir DBSCAN kümesine girmiyor; "
                       "bu çevredeki depremler dağınık." if daginik else
                       f"Bu yarıçapta M ≥ {MC} ana şok kaydı yok.")
        else:
            renkler = [PALETTE[i] if ad != "Diğer bölgeler" else t.other for i, (ad, _) in enumerate(parcalar)]
            segment_bar("Ana şokların bölgelere dağılımı",
                        [(ad, n, c) for (ad, n), c in zip(parcalar, renkler)]
                        + ([(NOISE, daginik, t.noise)] if daginik else []),
                        f"{tam(len(cevre_ana))} ana şok")
        st.page_link("sayfalar/kumeleme.py", label="Deprem bölgeleri nasıl bulundu?", icon=":material/arrow_forward:")

# ---- 5. Yıllara göre deprem sayısı
with st.container(key="glass_ilim_yillik"):
    panel_title("Yıllara göre deprem sayısı", f"İl merkezine {r} km'den yakın, M ≥ {MC}")
    y = yillik_sayilar(cevre, cevre_ana, ilk.year, int(df["yil"].max()))
    fig = go.Figure()
    fig.add_scatter(x=y["yil"], y=y["tum"], mode="lines+markers", name="Tüm depremler (artçılar dahil)",
                    line=dict(color=t.text2, width=2), marker=dict(size=5),
                    hovertemplate="%{x}: %{y} deprem<extra></extra>")
    fig.add_scatter(x=y["yil"], y=y["ana_sok"], mode="lines+markers", name="Ana şoklar",
                    line=dict(color=EVENT_COLORS["Ana şok"], width=2), marker=dict(size=5),
                    hovertemplate="%{x}: %{y} ana şok<extra></extra>")
    fig.update_xaxes(title=None, dtick=5)
    fig.update_yaxes(title="Deprem sayısı", rangemode="tozero")
    chart(style(fig, 320), key="ilim_yillik")
    if y["tum"].sum():
        zirve = y.loc[y["tum"].idxmax()]
        o_yil = cevre[cevre["yil"] == zirve.yil]
        en = o_yil.loc[o_yil["magnitude"].idxmax()]
        artci_aciklamasi = (" İki çizgi arasındaki açıklık artçılardan geliyor: büyük bir depremden sonra tüm deprem "
                            "sayısı sıçrar, ana şok sayısı çok daha düzgün kalır."
                            if zirve.tum >= 20 and zirve.tum >= 3 * zirve.ana_sok else "")
        st.caption(f"En çok deprem {int(zirve.yil)} yılında ({tam(int(zirve.tum))} deprem, bunların "
                   f"{tam(int(zirve.ana_sok))} tanesi ana şok). O yıl bu çevredeki en büyük deprem "
                   f"M{sayi(en.magnitude, 1)} ({en.time_utc.tz_convert('Europe/Istanbul'):%d.%m.%Y})."
                   + artci_aciklamasi)

# ---- 6. Not
st.info("Bu sayfa geçmiş verinin özetidir; tahmin veya risk değeri değildir. Resmi deprem tehlike bilgisi için "
        "[AFAD Türkiye Deprem Tehlike Haritası](https://tdth.afad.gov.tr)'na bakın.", icon=":material/info:")
