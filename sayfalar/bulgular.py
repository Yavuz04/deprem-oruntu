"""BULGULAR VE SONUÇ: üç analizin özet bulguları. Tüm sayılar veriden anında hesaplanır.

Hesaplar: findings() fonksiyonu, analiz/ klasöründeki fonksiyonları kullanır.
"""
import numpy as np
import pandas as pd
import streamlit as st

from analiz.artci import sequence_aftershocks
from analiz.kumeleme import NOISE, run_kmeans, silhouette
from analiz.kurallar import rule_measures, share_by_group
from arayuz.gorunum import page_header, sayi, tam, yuzde
from arayuz.veri_yukleme import load_all


df, ms, meta, _ = load_all()

page_header("Bulgular ve Sonuç", "Sonuç", meta)
st.caption("Bu sayfadaki tüm sayılar veriden canlı hesaplanır; veri güncellenirse kendiliğinden değişir.")


def rule(ms, a_col, a_val, c_col, c_val):
    """Tek bir kuralın (destek, güven, lift, ikisi birden görülen sayı, sol tarafın sayısı)."""
    r = rule_measures(ms, a_col, a_val, c_col, c_val)
    return r["destek"], r["guven"], r["lift"], r["n_ab"], r["n_a"]


@st.cache_data
def findings(df, ms):
    """Sayfadaki bütün sayıları tek seferde hesaplar (önbellekte tutulur)."""
    out = {}
    # ---- 1. Kümeleme: bölge sayısı, gürültü oranı, en büyük bölgeler, silhouette
    lab = ms["kume"].to_numpy()
    out["n_clusters"] = int(lab.max() + 1)
    out["noise"] = float((lab == -1).mean())
    top = ms[ms["bolge"] != NOISE]["bolge"].value_counts().head(5)
    out["top_regions"] = list(top.items())
    out["sil_db"] = silhouette(ms, lab)
    out["sil_km"] = silhouette(ms, run_kmeans(ms, out["n_clusters"]))
    # ---- 2. Artçılar: artçı oranı, büyüklüğe göre ortalama artçı, en büyük depremin artçı dizisi
    vc = df["olay_turu"].value_counts(normalize=True)
    out["af_share"] = float(vc.get("Artçı", 0) + vc.get("Öncü", 0))
    out["af_by_class"] = ms.groupby("buyukluk_sinifi")["artci_sayisi"].mean().to_dict()
    big = ms.sort_values("magnitude").iloc[-1]
    seq = sequence_aftershocks(df, big)
    t = seq["gun"]                                   # ana şoktan kaç gün sonra
    out["big"] = (str(big.time_utc)[:10], float(big.magnitude), len(seq),
                  float(seq["magnitude"].max()) if len(seq) else np.nan,
                  float((t < 1).mean()) if len(seq) else np.nan, float((t < 7).mean()) if len(seq) else np.nan)
    # ---- 3. Kurallar: büyüklük → artçı, bölge → derin deprem, mevsim / gün dilimi kontrolü
    out["r_mag"] = rule(ms, "buyukluk_sinifi", "M5-5.9", "artci_sinifi", "Çok artçı (10+)")
    out["r_mag6"] = rule(ms, "buyukluk_sinifi", "M6+", "artci_sinifi", "Çok artçı (10+)")
    deep = ms[ms["derinlik_sinifi"] == "Derin (>40 km)"]["bolge"].value_counts()
    deep_regions = []
    for reg in deep.index[:15]:
        if reg == NOISE:
            continue
        sup, conf, lift, n_ac, n_a = rule(ms, "bolge", reg, "derinlik_sinifi", "Derin (>40 km)")
        if n_a >= 30 and lift > 2 and conf >= 0.25:
            deep_regions.append((reg, conf, lift, n_a))
    out["deep_regions"] = sorted(deep_regions, key=lambda x: -x[2])[:3]
    out["deep_base"] = float((ms["derinlik_sinifi"] == "Derin (>40 km)").mean())
    out["m4_genel"] = float((ms["magnitude"] >= 4).mean())
    out["m4_mevsim"] = share_by_group(ms, "mevsim")["oran"].agg(["min", "max"]).tolist()
    out["m4_saat"] = share_by_group(ms, "gun_dilimi")["oran"].agg(["min", "max"]).tolist()
    return out


f = findings(df, ms)
pct = yuzde

st.header("Kullanılan veri madenciliği teknikleri")
st.markdown("""
| Görev | Teknik | Öğrenme türü | Ne bulundu? |
|---|---|---|---|
| Veri ön işleme | Temizleme, tekrar ayıklama, Mc ile indirgeme, ayrıklaştırma | – | Analize uygun, tutarlı katalog |
| Kümeleme | **DBSCAN** (yoğunluk tabanlı), **K-Means** (bölümleme tabanlı) | Denetimsiz | Deprem bölgeleri (fay zonları) |
| Küme değerlendirme | Silhouette ve k-mesafe grafiği | – | Parametre seçimi ve yöntem karşılaştırması |
| Ön işleme (alan bilgisi) | Gardner-Knopoff ile artçı ayrıştırma | Kural tabanlı | Bağımsız ana şok kataloğu |
| Birliktelik kuralları | **FP-Growth**; destek, güven, lift | Denetimsiz | Özellikler arası "eğer → ise" ilişkileri |
| Görsel doğrulama | Gruplara göre yüzde karşılaştırması (çubuk grafik) | – | Mevsim ve gün diliminin büyüklüğü etkilemediği |
""")

st.header("1 · Mekânsal örüntüler")
regions = ", ".join(f"**{r}** ({n})" for r, n in f["top_regions"])
st.markdown(
    f"- DBSCAN (eps = {sayi(meta['varsayilan_eps_km'], 0)} km, min_samples = {meta['varsayilan_min_samples']}) ana şokları "
    f"**{f['n_clusters']} deprem bölgesine** ayırdı; ana şokların {pct(f['noise'])} kadarı hiçbir yoğun bölgeye ait "
    f"olmayan *dağınık sismisite* olarak kaldı.\n"
    f"- En çok ana şok içeren bölgeler: {regions}.\n"
    f"- Bölgeler Kuzey Anadolu Fayı, Doğu Anadolu Fayı, Batı Anadolu graben sistemi ve Helen/Kıbrıs yayları "
    "gibi bilinen tektonik yapılar boyunca uzanıyor.\n"
    f"- Silhouette skoru K-Means için {sayi(f['sil_km'], 2)}, DBSCAN için {sayi(f['sil_db'], 2)}. Skor K-Means'i öne "
    "çıkarsa da bu, silhouette'in yuvarlak kümeleri ödüllendirmesinden kaynaklanıyor. Fay hatları gibi uzun "
    "kümelerde DBSCAN alan bilgisiyle daha tutarlı sonuç veriyor."
)

st.header("2 · Zamansal örüntüler (artçılar)")
ac = f["af_by_class"]
b_tarih, b_m, b_n, b_max, b_1g, b_7g = f["big"]
st.markdown(
    f"- Mc üstündeki depremlerin **{pct(f['af_share'])}** kadarı bir ana şokun artçısı veya öncüsü. Yani katalog "
    "zamanda bağımsız olaylardan oluşmuyor; bu yüzden kümeleme ve kurallar ana şoklar üzerinde yapıldı.\n"
    "- **Büyük depremler daha çok artçı üretiyor:** ortalama artçı sayısı "
    + ", ".join(f"{k} ana şoklarda **{sayi(ac[k], 1)}**" for k in ["M<4", "M4-4.9", "M5-5.9", "M6+"] if k in ac)
    + ".\n"
    + (f"- **Artçılar hızla azalıyor:** {pd.Timestamp(b_tarih).strftime('%d.%m.%Y')} M{sayi(b_m, 1)} depreminin "
       f"{tam(b_n)} artçısının {pct(b_1g)} kadarı ilk 24 saatte, {pct(b_7g)} kadarı ilk 7 günde geldi. "
       f"En büyük artçı M{sayi(b_max, 1)}." if b_n else "")
)

st.header("3 · Birliktelik kuralları")
s, c, l, n_ac, n_a = f["r_mag"]
s6, c6, l6, n6, na6 = f["r_mag6"]
deep_txt = "; ".join(f"**Bölge={r} → Derin (>40 km)**: güven {sayi(cf, 2)}, lift {sayi(lf, 1)}" for r, cf, lf, _ in f["deep_regions"])
st.markdown(
    f"- **Büyüklük=M5-5.9 → Çok artçı (10+)**: güven {sayi(c, 2)}, lift **{sayi(l, 0)}** ({n_ac}/{n_a} ana şok). "
    f"M6+ için güven {sayi(c6, 2)}. "
    "Ancak bu ilişki kısmen yöntemin kendisinden geliyor: Gardner-Knopoff'un artçı penceresi büyüklükle birlikte "
    "büyüdüğü için büyük ana şoklara daha çok artçı düşmesi zaten beklenir. Yani bu kural bir keşif değil, "
    "beklenen bir doğrulama.\n"
    f"- Derin depremler bölgeye bağlı: tüm ana şokların yalnızca {pct(f['deep_base'])} kadarı 40 km'den derin, "
    f"ama {deep_txt}. Bu bölgeler, Afrika levhasının Anadolu altına daldığı Helen ve Kıbrıs yaylarına karşılık "
    "geliyor. Yani kural madenciliği bilinen bir tektonik gerçeği veriden kendi başına buldu.\n"
    f"- **Mevsim** ve **gün dilimi** büyüklüğü etkilemiyor: M ≥ 4 ana şokların oranı mevsimlere göre "
    f"{pct(f['m4_mevsim'][0], 1)}–{pct(f['m4_mevsim'][1], 1)}, gün dilimlerine göre "
    f"{pct(f['m4_saat'][0], 1)}–{pct(f['m4_saat'][1], 1)} arasında (tüm ana şoklarda {pct(f['m4_genel'], 1)}). "
    "\"Depremler gece/yazın daha büyük olur\" gibi inanışları veri desteklemiyor. Bu özniteliklerle çıkan kurallar tesadüfi; bu yüzden Birliktelik Kuralları "
    "sayfasında varsayılan olarak kapalılar."
)

st.header("Sınırlılıklar")
st.markdown(
    f"- Mc = {sayi(meta['mc'], 1)} altındaki küçük depremler katalogda eksik olduğu için analiz dışında bırakıldı; "
    "sonuçlar yalnızca bu eşiğin üstündeki depremler için geçerli.\n"
    f"- Depremlerin {pct(meta['sabit_derinlik_orani'])} kadarında derinlik gerçek bir ölçüm değil (gizli eksik "
    "değer). Bunlar ayrı bir sınıfa alındı; derinlikle ilgili sonuçlar yalnızca ölçülmüş derinliklere dayanıyor.\n"
    "- Artçı ayrıştırma sabit bir zaman-mesafe penceresiyle yapıldı; çok büyük depremlerde uzaktaki artçıların bir "
    "kısmı pencerenin dışında kalabilir.\n"
    + ("- Veri AFAD'dan canlı güncellendiği için sayılar zamanla değişir; sonuçlar raporlanırken veri tarihi "
       "belirtilmelidir." if meta.get("mod") == "canli" else f"- Veri kaynağı: {meta['kaynak']}.")
)
st.header("Geliştirme önerileri")
st.markdown(
    "- **Sınıflandırma:** Bir ana şokun çok artçı üretip üretmeyeceğini büyüklük, derinlik ve bölge "
    "özniteliklerinden bir karar ağacıyla tahmin etmek\n"
    "- **Farklı kümeleme yöntemleri:** HDBSCAN veya OPTICS ile bölgeleri bulup DBSCAN sonuçlarıyla karşılaştırmak\n"
    "- **Ardışık örüntü madenciliği** (sequential pattern mining) ile bölgeler arası deprem göçünü incelemek"
)
st.header("Kaynakça")
st.markdown(
    "- Gardner, J. K. & Knopoff, L. (1974). *Is the sequence of earthquakes in Southern California, with "
    "aftershocks removed, Poissonian?* BSSA 64(5).\n"
    "- Wiemer, S. & Wyss, M. (2000). Mc için maksimum eğrilik yöntemi.\n"
    "- Ester, M. vd. (1996). DBSCAN. KDD-96.\n"
    "- Han, J., Pei, J. & Yin, Y. (2000). FP-Growth. SIGMOD."
)
