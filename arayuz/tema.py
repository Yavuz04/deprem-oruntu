"""TEMA: sitenin renkleri (koyu / açık) ve kenar çubuğundaki tema düğmesi.

Analizle ilgisi yoktur, yalnızca görünümdür. Renk değerleri .streamlit/config.toml ve style*.css ile aynı tutulur.
"""
import json
import os
import time
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------- Renkler
# Grafiklerdeki kategorik renkler. Hem koyu hem açık zeminde, renk körlüğü olanlar için de ayırt edilebilir
# olacak şekilde seçildi. 9. ve sonraki kümeler gri ("Diğer") gösterilir.
PALETTE = ["#0e9fae", "#e76624", "#9887ef", "#d28e05", "#e5489c", "#0aac23", "#2f6fd6", "#eb6263"]
EVENT_COLORS = {"Ana şok": "#0e9fae", "Artçı": "#9887ef", "Öncü": "#d28e05"}   # olay türlerinin sabit renkleri
EVENT_ORDER = ["Ana şok", "Artçı", "Öncü"]
ACCENT = "#0e9fae"                                                              # vurgu rengi (turkuaz)

# Temaya bağlı renkler. "seq" skalası iki temada da "az → çok" sırasında (az olan zemine yakın).
# Harita altlığı etiketsiz: hazır altlıkların yer adları İngilizce, Türkçe adları biz ekliyoruz (gorunum.py).
TEMALAR = {
    "koyu": dict(
        ad="koyu", ink="#eceef3", text="#c9ced8", text2="#a3a9b6", surface="#111318",
        grid="rgba(255,255,255,0.06)", axis="rgba(255,255,255,0.14)",
        other="#5b6272", noise="#363b46",                   # "Diğer kümeler" ve gürültü noktaları
        map_style="carto-darkmatter-nolabels", city="#b4bac6", region="#5f6675",
        legend_bg="rgba(14,16,21,0.78)", line="rgba(255,255,255,0.08)",
        hover_bg="#1b1e26", hover_border="rgba(255,255,255,0.14)",
        seq=["#0b2226", "#0d3a40", "#0f545c", "#117079", "#128c97", "#22a9b5", "#5cc5ce", "#9fdde2"],
        ring="236,238,243", halo="#0b0d12", logo="assets/logo.svg",
    ),
    "acik": dict(
        ad="acik", ink="#1d2029", text="#3f4550", text2="#5b6270", surface="#ffffff",
        grid="rgba(15,17,22,0.07)", axis="rgba(15,17,22,0.18)",
        other="#9aa4b2", noise="#d5d9df",
        map_style="carto-positron-nolabels", city="#3f4550", region="#8b95a3",
        legend_bg="rgba(255,255,255,0.88)", line="rgba(15,17,22,0.08)",
        hover_bg="#ffffff", hover_border="rgba(15,17,22,0.12)",
        seq=["#e3f6f8", "#bfe9ed", "#8fd8df", "#5dc3cd", "#2fa9b5", "#0e8f9c", "#0b6f79", "#0a515a"],
        ring="11,127,140", halo="#ffffff", logo="assets/logo-light.svg",
    ),
}

_CSS = Path(__file__).with_name("style.css")
_CSS_LIGHT = Path(__file__).with_name("style-light.css")


def tema_adi() -> str:
    """Bu ziyaretçinin teması ("koyu" / "acik"): Streamlit'in tarayıcıda o an uyguladığı tema.
    İlk ziyarette cihazın ayarı, sonrasında Görünüm düğmesiyle seçilen tema."""
    return "acik" if st.context.theme.type == "light" else "koyu"


class _Tema(dict):
    """Sözlüğe nokta ile erişim: T()["ink"] yerine T().ink yazılabilsin diye."""
    __getattr__ = dict.__getitem__


def T() -> _Tema:
    """Geçerli temanın renkleri: T().ink, T().seq ... (her ziyaretçiye ayrı; biri diğerini etkilemez)."""
    t = _Tema(TEMALAR[tema_adi()])
    if os.environ.get("MAP_STYLE"):
        t["map_style"] = os.environ["MAP_STYLE"]
    return t


def inject_css():
    """Tasarımın CSS'ini sayfaya ekler (app.py her çalışmada çağırır). Açık temada renkler style-light.css ile ezilir."""
    css = _CSS.read_text(encoding="utf-8")
    if tema_adi() == "acik":
        css += _CSS_LIGHT.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


# ---------------------------------------------------------------- Tema düğmesi
# Sayfa yolları (sayfalar/ içindeki dosya adları; ana sayfa "")
_SAYFALAR = ["", "canli", "ilim", "veri_on_isleme", "kumeleme", "artci", "kurallar", "bulgular"]

# Streamlit kendi bileşenlerinin temasını tarayıcıda (localStorage) "stActiveTheme-<yol>-v2" anahtarında tutar
# ve bunu Python'dan değiştirmenin resmi bir yolu yok. Bu yüzden küçük bir JavaScript seçimi o anahtara yazar,
# ekranı kısa bir solmayla örter ve sayfayı yeniden açar; sayfa yeni temayla başlar. (Streamlit 1.68'e göre.)
_TEMA_JS = """<script>(() => {
  const want = %(want)s, bg = %(bg)s, pages = %(pages)s;   /* istek no: %(nonce)s */
  try {
    let base = location.pathname;
    for (const p of pages) if (p && base.endsWith("/" + p)) { base = base.slice(0, -p.length); break; }
    if (!base.endsWith("/")) base += "/";
    for (const p of pages) localStorage.setItem(`stActiveTheme-${base + p}-v2`, JSON.stringify(want));
    localStorage.setItem(`stActiveTheme-${location.pathname}-v2`, JSON.stringify(want));
  } catch (e) {}
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const veil = document.createElement("div");
  veil.style.cssText = "position:fixed;inset:0;z-index:2147483647;pointer-events:none;opacity:0;background:" + bg
    + (still ? "" : ";transition:opacity 160ms cubic-bezier(0.23,1,0.32,1)");
  document.body.appendChild(veil);
  requestAnimationFrame(() => requestAnimationFrame(() => { veil.style.opacity = "1"; }));
  setTimeout(() => location.reload(), still ? 0 : 170);
})();</script>"""


def _tema_istendi():
    st.session_state["dz_tema_istek"] = st.session_state["dz_tema_secim"]


def tema_secici():
    """Kenar çubuğundaki Koyu / Açık düğmesi. Seçim değişince sayfa yeni temayla yeniden açılır."""
    ad = tema_adi()
    st.session_state.setdefault("dz_tema_secim", ad)
    st.segmented_control("Görünüm", ["koyu", "acik"], key="dz_tema_secim", required=True,
                         format_func=lambda k: ":material/dark_mode: Koyu" if k == "koyu"
                         else ":material/light_mode: Açık", on_change=_tema_istendi, width="stretch")
    istek = st.session_state.pop("dz_tema_istek", None)
    if istek and istek != ad:
        st.html(_TEMA_JS % dict(want=json.dumps("Light" if istek == "acik" else "Dark"),
                                bg=json.dumps("#f4f5f8" if istek == "acik" else "#0b0d12"),
                                pages=json.dumps(_SAYFALAR), nonce=time.time_ns()),
                unsafe_allow_javascript=True)
