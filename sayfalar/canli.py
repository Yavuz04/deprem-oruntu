"""CANLI TAKİP: AFAD'ın son depremleri, geçmiş örüntülerle yorumlanarak gösterilir.

Hesaplar: analiz/canli.py (bölge atama, artçı ilişkisi, beklenen artçı). Dakikada bir yenilenir.
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from analiz.canli import (OUTSIDE, aftershock_link, assign_region, expectations, mag_class, mean_aftershocks,
                          region_history)
from analiz.kumeleme import NOISE
from arayuz.gorunum import chart, map_layout, page_header, sayi, tablo, yuzde
from arayuz.tema import EVENT_COLORS
from arayuz.veri_yukleme import load_all
from veri_kaynaklari import afad


df, ms, meta, _ = load_all()

page_header("Canlı Takip", "Takip · AFAD son depremler")
st.markdown(
    "AFAD'ın yayımladığı son depremler, geçmiş veride bulunan örüntülerle yorumlanıyor: her deprem hangi "
    "**deprem bölgesine** düşüyor, yakın zamandaki büyük bir depremin **artçısı** olabilir mi ve büyükse geçmiş "
    "örüntülere göre **kaç artçı beklenir**?"
)
if meta.get("mod") != "canli":
    st.warning("Bu sayfa AFAD bağlantısı gerektiriyor. AFAD'a şu an ulaşılamıyor; birkaç dakika sonra tekrar dene.",
               icon=":material/cloud_off:")
    st.stop()

c1, c2, c3 = st.columns([2, 2, 1])
hours = c1.select_slider("Zaman aralığı", options=[6, 12, 24, 48, 72, 168], value=24,
                         format_func=lambda h: f"Son {h} saat" if h < 168 else "Son 7 gün")
minmag = c2.slider("En küçük büyüklük", 0.0, 4.0, 1.5, 0.5, format="%.1f",
                   help="Bu büyüklüğün altındaki depremler listede gösterilmez.")
auto = c3.toggle("Otomatik yenile", value=True, help="Açıkken liste her dakika AFAD'dan yenilenir.")


@st.cache_data(ttl=60, show_spinner=False)
def get_recent(hours, minmag):
    return afad.recent(hours, minmag), pd.Timestamp.now(tz="Europe/Istanbul")


@st.fragment(run_every=60 if auto else None)
def panel():
    try:
        ev, fetched = get_recent(hours, minmag)
    except afad.AfadError as e:
        st.error(f"AFAD'dan son depremler alınamadı: {e}")
        return
    if ev.empty:
        st.info("Bu aralıkta deprem yok.")
        return
    ev = ev.sort_values("time_utc", ascending=False).reset_index(drop=True)
    ev["bolge"] = assign_region(ev, ms, meta["varsayilan_eps_km"])
    ev = ev.join(aftershock_link(ev, ms))
    ev["zaman"] = ev["time_utc"].dt.tz_convert("Europe/Istanbul")
    st.caption(f"AFAD'dan son çekim: {fetched:%H:%M:%S} · dakikada bir yenilenir" if auto
               else f"AFAD'dan son çekim: {fetched:%H:%M:%S}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Deprem", len(ev))
    big = ev.loc[ev["magnitude"].idxmax()]
    m2.metric("En büyük", f"M{sayi(big.magnitude, 1)}", help=f"{big.yer}")
    m3.metric("Muhtemel artçı oranı", yuzde((ev["durum"] == "Muhtemel artçı").mean()),
              help="Gardner-Knopoff penceresine göre yakın zamandaki daha büyük bir depremin artçısı olabilecekler.")
    m4.metric("M ≥ 4", int((ev["magnitude"] >= 4).sum()))

    # ---- Öne çıkan deprem: çalışma alanı içindeki en büyük (alan dışı için katalogdan yorum yapılamaz)
    tab, by_mag = expectations(ms)
    inside = ev[ev["bolge"] != OUTSIDE]
    if inside.empty:
        st.info("Bu aralıkta çalışma alanı içinde deprem yok; alan dışındaki depremler yalnızca listede gösteriliyor.")
    else:
        featured(inside.loc[inside["magnitude"].idxmax()], tab, by_mag)
    events_map_and_table(ev)


def featured(big, tab, by_mag):
    reg = region_history(ms, big.bolge) if big.bolge != NOISE else {}
    with st.container(key="glass_featured"):
        st.markdown(f"#### Öne çıkan: M{sayi(big.magnitude, 1)} · {big.yer} · {big.zaman:%d.%m.%Y %H:%M}")
        lines = [f"- **Derinlik:** {sayi(big.depth_km, 1)} km"]
        if big.bolge != NOISE and reg:
            lines.append(f"- **Bölge:** {big.bolge}. Bu bölgede 1990'dan beri {reg['ana_sok']} ana şok kaydedildi; "
                         f"en büyüğü M{sayi(reg['en_buyuk'], 1)} ({reg['en_buyuk_tarih']}), "
                         f"{reg['m5_ustu']} tanesi M5 ve üstü, medyan derinlik {reg['medyan_derinlik']:.0f} km.")
        else:
            lines.append("- **Bölge:** Bilinen yoğun deprem bölgelerinin dışında (dağınık sismisite).")
        if big.durum == "Muhtemel artçı":
            lines.append(f"- **Muhtemelen artçı:** {big.ana_sok_zaman.tz_convert('Europe/Istanbul'):%d.%m.%Y} tarihli "
                         f"M{sayi(big.ana_sok_m, 1)} depreminin penceresinde ({sayi(big.ana_soka_km, 0)} km, "
                         f"{sayi(big.ana_soktan_gun, 1)} gün sonra).")
        else:
            lines.append("- **Bağımsız deprem:** Yakın zamanda, yakında daha büyük bir deprem yok; ana şok adayı.")
            if big.magnitude >= 3.5:
                mc = mag_class(big.magnitude)
                if mc in tab.index:
                    p_many = tab.loc[mc].get("Çok artçı (10+)", 0)
                    p_none = tab.loc[mc].get("Artçı yok", 0)
                    txt = (f"- **Geçmiş örüntülere göre:** {mc} sınıfındaki ana şokların {yuzde(p_none)} "
                           f"kadarında hiç artçı (M ≥ {sayi(meta['mc'], 1)}) olmadı, {yuzde(p_many)} kadarında "
                           "10'dan fazla oldu.")
                    ort = mean_aftershocks(by_mag, big.magnitude)
                    if ort:
                        aralik = f"M{sayi(ort[0], 1)}+" if ort[0] >= 7 else f"M{sayi(ort[0], 1)}–{sayi(ort[0] + 0.4, 1)}"
                        txt += f" {aralik} ana şokların ortalama artçı sayısı ≈ {sayi(ort[1], 0)}."
                    lines.append(txt)
        st.markdown("\n".join(lines))
        st.caption("Bu bir tahmin değil; geçmiş katalogda aynı özellikteki depremlerde ne olduğunun özetidir.")


def events_map_and_table(ev):
    left, right = st.columns([3, 2])
    with left:
        mp = ev.copy()
        mp["saat"] = mp["zaman"].dt.strftime("%d.%m %H:%M")
        mp["boyut"] = mp["magnitude"].clip(lower=1)
        fig = px.scatter_map(mp.iloc[::-1], lat="latitude", lon="longitude", color="durum", size="boyut",
                             size_max=16, opacity=0.85,
                             color_discrete_map={"Bağımsız": EVENT_COLORS["Ana şok"],
                                                 "Muhtemel artçı": EVENT_COLORS["Artçı"]},
                             category_orders={"durum": ["Bağımsız", "Muhtemel artçı"]},
                             hover_data={"saat": True, "yer": True, "magnitude": ":.1f", "depth_km": ":.1f",
                                         "bolge": True, "boyut": False, "latitude": False, "longitude": False},
                             labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "saat": "Zaman",
                                     "yer": "Yer", "bolge": "Bölge", "durum": ""})
        chart(map_layout(fig, 520), key="canli_harita")
    with right:
        t = ev[["zaman", "yer", "magnitude", "depth_km", "bolge", "durum"]].copy()
        t["zaman"] = t["zaman"].dt.strftime("%d.%m %H:%M")
        st.dataframe(tablo(t, {"magnitude": 1, "depth_km": 1}), hide_index=True, width="stretch", height=520,
                     column_config={"zaman": "Zaman (TSİ)", "yer": "Yer", "magnitude": "M",
                                    "depth_km": "Derinlik (km)", "bolge": "Bölge", "durum": "Durum"})


panel()
st.caption("Artçı ilişkisi Gardner-Knopoff pencereleriyle, bölge ise varsayılan DBSCAN kümeleriyle belirlenir. "
           "Analiz kataloğunun kapsadığı alanın (enlem 35–43°, boylam 25–45,5°) dışındaki depremler "
           f"'{OUTSIDE}' olarak etiketlenir ve öne çıkan deprem olarak seçilmez. Analiz sayfalarındaki arşiv en fazla birkaç dakikada bir güncellenir; bu sayfa ayrıca dakikada bir "
           "AFAD'a sorar.")
