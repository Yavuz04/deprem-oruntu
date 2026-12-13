"""Türkiye Deprem Verisinden Örüntü Madenciliği · sitenin giriş noktası.

Çalıştırma:  streamlit run app.py

Bu dosya yalnızca menüyü kurar ve seçilen sayfayı (sayfalar/ klasöründen) çalıştırır.
Projenin klasörleri:
    analiz/            ★ veri madenciliği kodu (ön işleme, artçı ayrımı, kümeleme, birliktelik kuralları)
    veri_kaynaklari/   AFAD ve EMSC'den veri çekme
    arayuz/            veri yükleme, grafik stili, tema
    sayfalar/          sitenin sayfaları
"""
import sys
from pathlib import Path

import streamlit as st

PAKETLER = ("analiz", "veri_kaynaklari", "arayuz")


def _kodu_tazele():
    """Kod dosyaları değiştiyse eski hâllerini bellekten at.

    Streamlit Cloud yeni commit'i çektiğinde sayfa dosyalarını yeniden okuyor ama içe aktarılmış modülleri
    bellekte tutabiliyor; o zaman yarısı yeni yarısı eski kod çalışıp hata veriyordu. Dosyaların değişme
    zamanları farklıysa bu paketlerin modülleri silinir ve diskten yeniden yüklenir.
    """
    kok = Path(__file__).parent
    imza = tuple(sorted((str(p), p.stat().st_mtime_ns) for ad in PAKETLER for p in (kok / ad).glob("*.py")))
    analiz_paketi = sys.modules.get("analiz")
    if analiz_paketi is not None and getattr(analiz_paketi, "_imza", None) != imza:
        for ad in [ad for ad in sys.modules if ad.split(".")[0] in PAKETLER]:
            sys.modules.pop(ad, None)
    import analiz
    analiz._imza = imza


_kodu_tazele()
# Aşağıdaki içe aktarmalar _kodu_tazele()'den sonra olmalı
from arayuz.tema import T, inject_css, tema_secici  # noqa: E402
from arayuz.veri_yukleme import load_all, render_data_status  # noqa: E402

GITHUB = "https://github.com/Yavuz04/deprem-oruntu"

st.set_page_config(
    page_title="Deprem Örüntü Madenciliği", page_icon="🌍", layout="wide",
    menu_items={"About": f"**Türkiye Deprem Verisinden Örüntü Madenciliği**\n\nKaynak kod: {GITHUB}"},
)
inject_css()
st.logo(T().logo, size="large")

# Menü: Takip (genel bakış ve canlı veri) → Analiz (veri madenciliği adımları) → Sonuç
pages = {
    "Takip": [
        st.Page("sayfalar/genel_bakis.py", title="Genel Bakış", icon=":material/public:", default=True),
        st.Page("sayfalar/canli.py", title="Canlı Takip", icon=":material/sensors:"),
        st.Page("sayfalar/ilim.py", title="İlim", icon=":material/location_on:"),
    ],
    "Analiz": [
        st.Page("sayfalar/veri_on_isleme.py", title="Veri ve Ön İşleme", icon=":material/cleaning_services:"),
        st.Page("sayfalar/kumeleme.py", title="1 · Deprem Bölgeleri", icon=":material/scatter_plot:"),
        st.Page("sayfalar/artci.py", title="2 · Artçı Analizi", icon=":material/timeline:"),
        st.Page("sayfalar/kurallar.py", title="3 · Birliktelik Kuralları", icon=":material/account_tree:"),
    ],
    "Sonuç": [
        st.Page("sayfalar/bulgular.py", title="Bulgular ve Sonuç", icon=":material/lightbulb:"),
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
