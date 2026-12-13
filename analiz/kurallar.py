"""ADIM 4 · BİRLİKTELİK KURALLARI: ana şokların özellikleri arasında "eğer X ise Y" kuralları (FP-Growth).

Market sepeti benzetmesi:
  sepet  = bir ana şok
  ürünler = o depremin özellikleri: "Bölge=Van", "Derinlik=Sığ (10-20 km)", "Artçı=Çok artçı (10+)" ...

Ölçüler (N = toplam ana şok sayısı):
  destek(X→Y) = X ve Y'nin birlikte görüldüğü ana şok sayısı / N          → kural ne kadar yaygın?
  güven(X→Y)  = X ve Y'nin birlikte görüldüğü sayı / X'in görüldüğü sayı  → X varken Y'nin görülme oranı
  lift(X→Y)   = güven / Y'nin genel oranı                                → 1: ilişki yok, >1: pozitif ilişki
"""
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from .on_isleme import FIXED_DEPTH_LABEL

# Sepete girebilecek özellikler: {sütun adı: kuralda görünecek kısa ad}
ATTRIBUTES = {
    "bolge": "Bölge",
    "derinlik_sinifi": "Derinlik",
    "buyukluk_sinifi": "Büyüklük",
    "artci_sinifi": "Artçı",
    "mevsim": "Mevsim",
    "gun_dilimi": "Gün dilimi",
    "donem": "Dönem",
}


def build_transactions(ms: pd.DataFrame, attrs: list[str]) -> pd.DataFrame:
    """Ana şok tablosunu sepet tablosuna çevirir (one-hot kodlama).

    Her satır bir ana şok, her sütun bir öğe ("Derinlik=Sığ (10-20 km)" gibi), değerler True/False.
    """
    parts = []
    for col in attrs:
        name = ATTRIBUTES[col]
        parts.append(pd.get_dummies(ms[col].astype(str), prefix=name, prefix_sep="=").astype(bool))   # ★ one-hot
    # Sabitlenmiş derinlik gerçek bir ölçüm değil: sepete öğe olarak girmez, kural üretmez
    return pd.concat(parts, axis=1).drop(columns=[f"{ATTRIBUTES['derinlik_sinifi']}={FIXED_DEPTH_LABEL}"],
                                         errors="ignore")


def mine_rules(ms: pd.DataFrame, attrs: list[str], min_support: float = 0.01,
               min_confidence: float = 0.5, min_lift: float = 1.2, max_len: int = 3) -> tuple[pd.DataFrame, int]:
    """FP-Growth ile kural çıkarır. Döner: (kurallar tablosu, sık öğe kümesi sayısı).

    İki aşama:
      1. fpgrowth:          destek ≥ min_support olan sık öğe kümeleri bulunur
      2. association_rules: bunlardan güven ≥ min_confidence olan kurallar üretilir, sonra lift ≥ min_lift süzülür
    Kurallar lift'e göre sıralanır (en "ilginç" ilişki en üstte).
    """
    tx = build_transactions(ms, attrs)
    freq = fpgrowth(tx, min_support=min_support, use_colnames=True, max_len=max_len)          # ★ 1. aşama
    if freq.empty:
        return pd.DataFrame(), 0
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence,         # ★ 2. aşama
                              num_itemsets=len(tx))
    rules = rules[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return pd.DataFrame(), len(freq)
    # Okunur biçim: {"Bölge=Van", "Derinlik=Sığ"} → "Bölge=Van VE Derinlik=Sığ"
    rules["eğer"] = rules["antecedents"].apply(lambda s: " VE ".join(sorted(s)))
    rules["ise"] = rules["consequents"].apply(lambda s: " VE ".join(sorted(s)))
    rules["kural_sayisi_ornek"] = (rules["support"] * len(tx)).round().astype(int)
    out = rules[["eğer", "ise", "support", "confidence", "lift", "kural_sayisi_ornek",
                 "antecedents", "consequents"]].rename(columns={
        "support": "destek", "confidence": "güven", "kural_sayisi_ornek": "olay_sayısı"})
    return out.sort_values(["lift", "güven"], ascending=False).reset_index(drop=True), len(freq)


def drop_redundant(rules: pd.DataFrame, min_gain: float = 1.05) -> pd.DataFrame:
    """Gereksiz uzun kuralları atar.

    "A VE B → Y" kuralı, daha kısa "A → Y" kuralından lift olarak en az %5 daha iyi değilse gereksizdir:
    B'yi eklemek yeni bir bilgi katmıyor demektir.
    """
    keep = []
    for _, r in rules.iterrows():
        shorter = rules[(rules["consequents"] == r["consequents"]) &
                        (rules["antecedents"].apply(lambda a: a < r["antecedents"]))]   # a < b: a, b'nin alt kümesi
        keep.append(shorter.empty or r["lift"] > shorter["lift"].max() * min_gain)
    return rules[keep]


def rule_measures(ms: pd.DataFrame, a_col: str, a_val: str, c_col: str, c_val: str) -> dict:
    """Tek bir "a_col=a_val → c_col=c_val" kuralının sayıları ve destek, güven, lift değeri (elle hesap).

    Örnek: rule_measures(ms, "buyukluk_sinifi", "M5-5.9", "artci_sinifi", "Çok artçı (10+)")
    """
    A = ms[a_col] == a_val                 # sol taraf (eğer) doğru olan ana şoklar
    B = ms[c_col] == c_val                 # sağ taraf (ise) doğru olan ana şoklar
    n, n_a, n_b, n_ab = len(ms), int(A.sum()), int(B.sum()), int((A & B).sum())
    destek = (A & B).mean()
    guven = n_ab / max(n_a, 1)
    lift = guven / max(B.mean(), 1e-9)
    return dict(n=n, n_a=n_a, n_b=n_b, n_ab=n_ab, destek=destek, guven=guven, lift=lift)


def share_by_group(ms: pd.DataFrame, col: str, min_mag: float = 4.0) -> pd.DataFrame:
    """Her grupta (ör. her mevsimde) ana şokların yüzde kaçı M ≥ 4? Sütunlar: grup, ana_sok, oran.

    Kuralları doğrulamak için: mevsim büyüklüğü etkileseydi bazı mevsimlerde oran belirgin yüksek olurdu.
    """
    g = ms.groupby(col)["magnitude"].agg(ana_sok="size", oran=lambda m: (m >= min_mag).mean())
    return g.reset_index().rename(columns={col: "grup"})
