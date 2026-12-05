"""Türkiye Deprem Verisinden Örüntü Madenciliği — Streamlit uygulaması.

Çalıştırma:  streamlit run app.py
"""
import streamlit as st

from src.ui import load_all, render_data_status

GITHUB = "https://github.com/Yavuz04/deprem-oruntu"

st.set_page_config(
    page_title="Deprem Örüntü Madenciliği", page_icon="🌍", layout="wide",
    menu_items={"About": "**Türkiye Deprem Verisinden Örüntü Madenciliği**\n\n"
                         f"Veri Madenciliği dersi final projesi. Kaynak kod: {GITHUB}"},
)

pages = [
    st.Page("views/genel_bakis.py", title="Genel Bakış", icon=":material/public:", default=True),
    st.Page("views/canli.py", title="Canlı Takip", icon=":material/sensors:"),
    st.Page("views/veri_on_isleme.py", title="Veri ve Ön İşleme", icon=":material/cleaning_services:"),
    st.Page("views/kumeleme.py", title="1 · Deprem Bölgeleri (Kümeleme)", icon=":material/scatter_plot:"),
    st.Page("views/artci.py", title="2 · Artçı Analizi", icon=":material/timeline:"),
    st.Page("views/kurallar.py", title="3 · Birliktelik Kuralları", icon=":material/account_tree:"),
    st.Page("views/bulgular.py", title="Bulgular ve Sonuç", icon=":material/lightbulb:"),
]
nav = st.navigation(pages)
_, _, meta, _ = load_all()          # ilk açılışta AFAD arşivini kurar / günceller
render_data_status(meta)
with st.sidebar:
    st.divider()
    st.caption(":material/school: Veri Madenciliği dersi · final projesi\n\n"
               "Sayfalardaki **Ders notu** kutuları kullanılan yöntemleri adım adım anlatır.\n\n"
               f"[Kaynak kod (GitHub)]({GITHUB})")
nav.run()
