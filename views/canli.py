import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import afad
from src.clustering import NOISE
from src.live import aftershock_link, assign_region, expectations, mag_class, region_history
from src.ui import PALETTE, load_all, map_layout

df, ms, meta, _ = load_all()

st.title("Canlı Takip")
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
minmag = c2.slider("En küçük büyüklük", 0.0, 4.0, 1.5, 0.5)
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
    m2.metric("En büyük", f"M{big.magnitude:.1f}", help=f"{big.yer}")
    m3.metric("Muhtemel artçı oranı", f"%{(ev['durum'] == 'Muhtemel artçı').mean() * 100:.0f}")
    m4.metric("M ≥ 4", int((ev["magnitude"] >= 4).sum()))

    # ---- Öne çıkan deprem: aralıktaki en büyük
    tab, a, alpha = expectations(ms)
    reg = region_history(ms, big.bolge) if big.bolge != NOISE else {}
    with st.container(border=True):
        st.markdown(f"#### Öne çıkan: M{big.magnitude:.1f} · {big.yer} · {big.zaman:%d.%m.%Y %H:%M}")
        lines = [f"- **Derinlik:** {big.depth_km:.1f} km"]
        if big.bolge != NOISE and reg:
            lines.append(f"- **Bölge:** {big.bolge}. Bu bölgede 1990'dan beri {reg['ana_sok']} ana şok kaydedildi; "
                         f"en büyüğü M{reg['en_buyuk']:.1f} ({reg['en_buyuk_tarih']}), "
                         f"{reg['m5_ustu']} tanesi M5 ve üstü, medyan derinlik {reg['medyan_derinlik']:.0f} km.")
        else:
            lines.append("- **Bölge:** Bilinen yoğun deprem bölgelerinin dışında (dağınık sismisite).")
        if big.durum == "Muhtemel artçı":
            lines.append(f"- **Muhtemelen artçı:** {big.ana_sok_zaman.tz_convert('Europe/Istanbul'):%d.%m.%Y} tarihli "
                         f"M{big.ana_sok_m:.1f} depreminin penceresinde ({big.ana_soka_km:.0f} km, "
                         f"{big.ana_soktan_gun:.1f} gün sonra).")
        else:
            lines.append("- **Bağımsız deprem:** Yakın zamanda, yakında daha büyük bir deprem yok; ana şok adayı.")
            if big.magnitude >= 3.5 and np.isfinite(alpha):
                mc = mag_class(big.magnitude)
                if mc in tab.index:
                    p_many = tab.loc[mc].get("Çok artçı (10+)", 0)
                    p_none = tab.loc[mc].get("Artçı yok", 0)
                    lines.append(f"- **Geçmiş örüntülere göre:** {mc} sınıfındaki ana şokların %{p_none * 100:.0f} "
                                 f"kadarında hiç artçı (M ≥ {meta['mc']:.1f}) olmadı, %{p_many * 100:.0f} kadarında 10'dan "
                                 f"fazla oldu. Üretkenlik ilişkisine göre beklenen ortalama artçı sayısı "
                                 f"≈ {10 ** (a + alpha * big.magnitude):.0f}.")
        st.markdown("\n".join(lines))
        st.caption("Bu bir tahmin değil; geçmiş katalogda aynı özellikteki depremlerde ne olduğunun özetidir.")

    left, right = st.columns([3, 2])
    with left:
        mp = ev.copy()
        mp["saat"] = mp["zaman"].dt.strftime("%d.%m %H:%M")
        mp["boyut"] = mp["magnitude"].clip(lower=1)
        fig = px.scatter_map(mp.iloc[::-1], lat="latitude", lon="longitude", color="durum", size="boyut",
                             size_max=16, opacity=0.85,
                             color_discrete_map={"Bağımsız": PALETTE[0], "Muhtemel artçı": PALETTE[1]},
                             category_orders={"durum": ["Bağımsız", "Muhtemel artçı"]},
                             hover_data={"saat": True, "yer": True, "magnitude": ":.1f", "depth_km": ":.1f",
                                         "bolge": True, "boyut": False, "latitude": False, "longitude": False},
                             labels={"magnitude": "Büyüklük", "depth_km": "Derinlik (km)", "saat": "Zaman",
                                     "yer": "Yer", "bolge": "Bölge", "durum": ""})
        st.plotly_chart(map_layout(fig, 520), use_container_width=True, key=f"canli_harita")
    with right:
        t = ev[["zaman", "yer", "magnitude", "depth_km", "bolge", "durum"]].copy()
        t["zaman"] = t["zaman"].dt.strftime("%d.%m %H:%M")
        st.dataframe(t, hide_index=True, use_container_width=True, height=520,
                     column_config={"zaman": "Zaman (TSİ)", "yer": "Yer",
                                    "magnitude": st.column_config.NumberColumn("M", format="%.1f"),
                                    "depth_km": st.column_config.NumberColumn("Derinlik", format="%.1f km"),
                                    "bolge": "Bölge", "durum": "Durum"})


panel()
st.caption("Artçı ilişkisi Gardner-Knopoff pencereleriyle, bölge ise varsayılan DBSCAN kümeleriyle belirlenir. "
           f"Analiz sayfalarındaki arşiv en fazla birkaç dakikada bir güncellenir; bu sayfa ayrıca dakikada bir "
           "AFAD'a sorar.")
