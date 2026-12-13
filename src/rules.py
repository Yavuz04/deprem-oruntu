"""Birliktelik kuralları: her ana şok bir "sepet", özellikleri ise sepetteki "ürünler"."""
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from .preprocess import FIXED_DEPTH_LABEL

# Kullanıcının seçebileceği öznitelikler: (sütun, kural içinde görünecek kısa ad)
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
    """Her satır bir ana şok; 'Derinlik=Sığ (10-20 km)' gibi ikili (True/False) sütunlar."""
    parts = []
    for col in attrs:
        name = ATTRIBUTES[col]
        parts.append(pd.get_dummies(ms[col].astype(str), prefix=name, prefix_sep="=").astype(bool))
    # Sabitlenmiş (kurumun varsayılan) derinlik bir ölçüm değil: sepete öğe olarak girmez, kural üretmez
    return pd.concat(parts, axis=1).drop(columns=[f"{ATTRIBUTES['derinlik_sinifi']}={FIXED_DEPTH_LABEL}"],
                                         errors="ignore")


def mine_rules(ms: pd.DataFrame, attrs: list[str], min_support: float = 0.01,
               min_confidence: float = 0.5, min_lift: float = 1.2, max_len: int = 3) -> tuple[pd.DataFrame, int]:
    tx = build_transactions(ms, attrs)
    freq = fpgrowth(tx, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return pd.DataFrame(), 0
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence,
                              num_itemsets=len(tx))
    rules = rules[rules["lift"] >= min_lift].copy()
    if rules.empty:
        return pd.DataFrame(), len(freq)
    rules["eğer"] = rules["antecedents"].apply(lambda s: " VE ".join(sorted(s)))
    rules["ise"] = rules["consequents"].apply(lambda s: " VE ".join(sorted(s)))
    rules["kural_sayisi_ornek"] = (rules["support"] * len(tx)).round().astype(int)
    out = rules[["eğer", "ise", "support", "confidence", "lift", "kural_sayisi_ornek",
                 "antecedents", "consequents"]].rename(columns={
        "support": "destek", "confidence": "güven", "kural_sayisi_ornek": "olay_sayısı"})
    return out.sort_values(["lift", "güven"], ascending=False).reset_index(drop=True), len(freq)


def share_by_group(ms: pd.DataFrame, col: str, min_mag: float = 4.0) -> pd.DataFrame:
    """Her grupta (ör. her mevsimde) ana şokların yüzde kaçı min_mag ve üstü? Sütunlar: grup, ana_sok, oran."""
    g = ms.groupby(col)["magnitude"].agg(ana_sok="size", oran=lambda m: (m >= min_mag).mean())
    return g.reset_index().rename(columns={col: "grup"})
