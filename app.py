"""Türkiye Deprem Verisinden Örüntü Madenciliği — Streamlit uygulaması.

Çalıştırma:  streamlit run app.py
"""
import streamlit as st

from src.ui import T, inject_css, load_all, render_data_status, tema_secici

GITHUB = "https://github.com/Yavuz04/deprem-oruntu"

st.set_page_config(
    page_title="Deprem Örüntü Madenciliği", page_icon="🌍", layout="wide",
    menu_items={"About": f"**Türkiye Deprem Verisinden Örüntü Madenciliği**\n\nKaynak kod: {GITHUB}"},
)
inject_css()
st.logo(T().logo, size="large")

# Menü bölümlere ayrıldı: kullanıcı nerede olduğunu ve analizlerin sırasını tek bakışta görür
pages = {
    "Takip": [
        st.Page("views/genel_bakis.py", title="Genel Bakış", icon=":material/public:", default=True),
        st.Page("views/canli.py", title="Canlı Takip", icon=":material/sensors:"),
    ],
    "Analiz": [
        st.Page("views/veri_on_isleme.py", title="Veri ve Ön İşleme", icon=":material/cleaning_services:"),
        st.Page("views/kumeleme.py", title="1 · Deprem Bölgeleri", icon=":material/scatter_plot:"),
        st.Page("views/artci.py", title="2 · Artçı Analizi", icon=":material/timeline:"),
        st.Page("views/kurallar.py", title="3 · Birliktelik Kuralları", icon=":material/account_tree:"),
    ],
    "Sonuç": [
        st.Page("views/bulgular.py", title="Bulgular ve Sonuç", icon=":material/lightbulb:"),
    ],
}
nav = st.navigation(pages)
_, _, meta, _ = load_all()          # ilk açılışta AFAD arşivini kurar / günceller
render_data_status(meta)
with st.sidebar:
    st.divider()
    tema_secici()
    st.caption("Sayfalardaki **Yöntem notu** kutuları kullanılan yöntemleri adım adım anlatır.\n\n"
               f"[Kaynak kod (GitHub)]({GITHUB})")
nav.run()
