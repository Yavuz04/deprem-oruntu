import numpy as np
import pandas as pd
import streamlit as st

from src.clustering import NOISE, quality_scores, run_kmeans
from src.decluster import fit_omori, productivity_fit
from src.rules import independence_check
from src.ui import load_all, page_header, sayi, yuzde

df, ms, meta, _ = load_all()

page_header("Bulgular ve Sonuç", "Sonuç", meta)
st.caption("Bu sayfadaki tüm sayılar veriden canlı hesaplanır; veri güncellenirse kendiliğinden değişir.")


def rule(ms, a_col, a_val, c_col, c_val):
    """Tek bir kuralın destek, güven ve lift değeri."""
    A = ms[a_col] == a_val
    Cc = ms[c_col] == c_val
    sup = (A & Cc).mean()
    conf = (A & Cc).sum() / max(A.sum(), 1)
    return sup, conf, conf / max(Cc.mean(), 1e-9), int((A & Cc).sum()), int(A.sum())


@st.cache_data
def findings(df, ms):
    out = {}
    # Kümeleme
    lab = ms["kume"].to_numpy()
    out["n_clusters"] = int(lab.max() + 1)
    out["noise"] = float((lab == -1).mean())
    top = ms[ms["bolge"] != NOISE]["bolge"].value_counts().head(5)
    out["top_regions"] = list(top.items())
    q_db = quality_scores(ms, lab)
    q_km = quality_scores(ms, run_kmeans(ms, out["n_clusters"]))
    out["sil_db"], out["sil_km"] = q_db["silhouette"], q_km["silhouette"]
    # Artçı
    vc = df["olay_turu"].value_counts(normalize=True)
    out["af_share"] = float(vc.get("Artçı", 0) + vc.get("Öncü", 0))
    _, a, alpha = productivity_fit(ms)
    out["alpha"] = alpha
    b5 = ms[(ms["magnitude"] >= 5) & (ms["artci_sayisi"] > 0)]
    out["bath"] = float(b5["bath_farki"].mean())
    out["bath_n"] = len(b5)
    big = ms.sort_values("magnitude").iloc[-1]
    seq = df[(df["dizi_id"] == big.dizi_id) & (df["olay_turu"] == "Artçı")]
    t = (seq["time_utc"] - big.time_utc).dt.total_seconds() / 86400
    out["omori"] = fit_omori(t.to_numpy(), t_start=0.01)
    out["big"] = (str(big.time_utc)[:10], float(big.magnitude))
    p_vals = []
    for _, r in ms[ms["magnitude"] >= 6].iterrows():
        s = df[(df["dizi_id"] == r.dizi_id) & (df["olay_turu"] == "Artçı")]
        f = fit_omori(((s["time_utc"] - r.time_utc).dt.total_seconds() / 86400).to_numpy(), t_start=0.01)
        if f.get("ok") and f["N"] >= 50:
            p_vals.append(f["p"])
    out["p_all"] = (float(np.median(p_vals)), len(p_vals), float(np.percentile(p_vals, 25)),
                    float(np.percentile(p_vals, 75))) if p_vals else None
    # Kurallar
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
    out["chi_season"] = independence_check(ms, "mevsim", "buyukluk_sinifi")["p"]
    out["chi_hour"] = independence_check(ms, "gun_dilimi", "buyukluk_sinifi")["p"]
    out["chi_mag_af"] = independence_check(ms, "buyukluk_sinifi", "artci_sinifi")
    return out


f = findings(df, ms)
pct = yuzde

st.header("Kullanılan veri madenciliği teknikleri")
st.markdown("""
| Görev | Teknik | Öğrenme türü | Ne bulundu? |
|---|---|---|---|
| Veri ön işleme | Temizleme, tekrar ayıklama, Mc ile indirgeme, ayrıklaştırma | – | Analize uygun, tutarlı katalog |
| Kümeleme | **DBSCAN** (yoğunluk tabanlı), **K-Means** (bölümleme tabanlı) | Denetimsiz | Deprem bölgeleri (fay zonları) |
| Küme değerlendirme | Silhouette, Davies-Bouldin, k-mesafe ve dirsek grafikleri | – | Parametre seçimi ve yöntem karşılaştırması |
| Ön işleme (alan bilgisi) | Gardner-Knopoff ile artçı ayrıştırma | Kural tabanlı | Bağımsız ana şok kataloğu |
| Birliktelik kuralları | **FP-Growth**; destek, güven, lift | Denetimsiz | Özellikler arası "eğer → ise" ilişkileri |
| İstatistiksel doğrulama | Ki-kare bağımsızlık testi, Cramér V | – | Hangi kuralların tesadüf olmadığı |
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
om = f["omori"]
pa = f["p_all"]
st.markdown(
    f"- Mc üstündeki depremlerin **{pct(f['af_share'])}** kadarı bir ana şokun artçısı veya öncüsü. Yani katalog "
    "zamanda bağımsız olaylardan oluşmuyor; bu yüzden kümeleme ve kurallar ana şoklar üzerinde yapıldı.\n"
    f"- **Üretkenlik:** Büyüklükte 1 birimlik artış ortalama artçı sayısını yaklaşık **{sayi(10 ** f['alpha'], 0)} kat** "
    f"artırıyor (α = {sayi(f['alpha'], 2)}).\n"
    f"- **Båth yasası:** M ≥ 5 olan {f['bath_n']} ana şokta en büyük artçı ana şoktan ortalama "
    f"**{sayi(f['bath'], 2)}** birim küçük (literatür: ~1,2).\n"
    + (f"- **Omori yasası:** {pd.Timestamp(f['big'][0]).strftime('%d.%m.%Y')} M{sayi(f['big'][1], 1)} depreminin artçıları n(t) = K/(t+c)^p ile "
       f"**p = {sayi(om['p'], 2)}** olacak şekilde azalıyor. " if om.get("ok") else "")
    + (f"En az 50 artçısı olan {pa[1]} M ≥ 6 dizide p'nin medyanı **{sayi(pa[0], 2)}** "
       f"(çeyrekler arası {sayi(pa[2], 2)}–{sayi(pa[3], 2)}); "
       "literatürde genellikle 0,9–1,5 arası." if pa else "")
)

st.header("3 · Birliktelik kuralları")
s, c, l, n_ac, n_a = f["r_mag"]
s6, c6, l6, n6, na6 = f["r_mag6"]
deep_txt = "; ".join(f"**Bölge={r} → Derin (>40 km)**: güven {sayi(cf, 2)}, lift {sayi(lf, 1)}" for r, cf, lf, _ in f["deep_regions"])
chi = f["chi_mag_af"]
st.markdown(
    f"- **Büyüklük=M5-5.9 → Çok artçı (10+)**: güven {sayi(c, 2)}, lift **{sayi(l, 0)}** ({n_ac}/{n_a} ana şok). "
    f"M6+ için güven {sayi(c6, 2)}. Büyüklük ile artçı sınıfı arasındaki ilişki güçlü (Cramér V = {sayi(chi['cramers_v'], 2)}). "
    "Ancak bu ilişki kısmen yöntemin kendisinden geliyor: Gardner-Knopoff'un artçı penceresi büyüklükle birlikte "
    "büyüdüğü için büyük ana şoklara daha çok artçı düşmesi zaten beklenir. Yani bu kural bir keşif değil, "
    "beklenen bir doğrulama.\n"
    f"- Derin depremler bölgeye bağlı: tüm ana şokların yalnızca {pct(f['deep_base'])} kadarı 40 km'den derin, "
    f"ama {deep_txt}. Bu bölgeler, Afrika levhasının Anadolu altına daldığı Helen ve Kıbrıs yaylarına karşılık "
    "geliyor. Yani kural madenciliği bilinen bir tektonik gerçeği veriden kendi başına buldu.\n"
    f"- **Mevsim** ve **gün dilimi** ile büyüklük arasında anlamlı ilişki bulunamadı (ki-kare p = "
    f"{sayi(f['chi_season'], 2)} ve {sayi(f['chi_hour'], 2)}). \"Depremler gece/yazın daha büyük olur\" gibi "
    "inanışları veri desteklemiyor. Bu özniteliklerle çıkan kurallar tesadüfi; bu yüzden Birliktelik Kuralları "
    "sayfasında varsayılan olarak kapalılar."
)

st.header("Sınırlılıklar")
st.markdown(
    f"- Katalog farklı büyüklük ölçeklerini (Md, ML, mb, Mw) karıştırıyor. Tek bir Mw ölçeğine dönüştürme "
    "yapılmadı.\n"
    f"- Kaynak katalog **M ≥ 3,0** ile süzülmüş geliyor; Mc = {sayi(meta['mc'], 1)} bu kesimin hemen üstü. "
    "1990'larda gerçek tamamlanmışlık muhtemelen daha yüksekti (~3,5–3,6), bu yüzden o dönemin deprem sayıları "
    "dikkatle yorumlanmalı.\n"
    f"- Depremlerin {pct(meta['sabit_derinlik_orani'])} kadarında derinlik çözülemediği için sabit bir değer "
    "(0/5/10/33 km) atanmış. Bu depremler ayrı bir *Belirsiz (sabit derinlik)* sınıfına alındı ve kurallara "
    "girmiyor; derinlikle ilgili sonuçlar yalnızca derinliği çözülmüş depremlere dayanıyor.\n"
    "- Gardner-Knopoff depremi nokta kabul eder. M7+ depremlerin yüzlerce km'lik kırıklarında artçıların bir "
    "kısmı pencere dışında kalabilir.\n"
    + ("- AFAD kataloğu canlı güncellendiği için sayılar zamanla değişir; sonuçlar raporlanırken veri tarihi "
       "belirtilmelidir." if meta.get("mod") == "canli" else
       f"- Veri kaynağı: {meta['kaynak']}. AFAD kataloğu ile karşılaştırma ileriki çalışma olarak bırakıldı.")
)
st.header("Geliştirme önerileri")
st.markdown(
    "- Büyüklükleri Türkiye için türetilmiş dönüşüm bağıntılarıyla tek Mw ölçeğine getirmek\n"
    "- Bölgelere göre b-değeri haritası çıkarmak\n"
    "- Gardner-Knopoff yerine Reasenberg veya en yakın komşu (Zaliapin) yöntemiyle artçı ayrıştırma yapıp sonuçları "
    "karşılaştırmak\n"
    "- Ardışık örüntü madenciliği (sequential pattern mining) ile bölgeler arası deprem göçünü incelemek"
)
st.header("Kaynakça")
st.markdown(
    "- Gardner, J. K. & Knopoff, L. (1974). *Is the sequence of earthquakes in Southern California, with "
    "aftershocks removed, Poissonian?* BSSA 64(5).\n"
    "- Utsu, T. (1961); Ogata, Y. (1983). Değiştirilmiş Omori yasası ve en çok olabilirlik kestirimi.\n"
    "- Båth, M. (1965). *Lateral inhomogeneities of the upper mantle.* Tectonophysics 2.\n"
    "- Aki, K. (1965). Maximum likelihood estimate of b in the formula log N = a − bM.\n"
    "- Wiemer, S. & Wyss, M. (2000). Mc için maksimum eğrilik yöntemi.\n"
    "- Ester, M. vd. (1996). DBSCAN. KDD-96.\n"
    "- Han, J., Pei, J. & Yin, Y. (2000). FP-Growth. SIGMOD."
)
