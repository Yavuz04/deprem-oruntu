"""VERİ MADENCİLİĞİ KODU (sunumda anlatılacak kısım).

Dosyalar, analizin sırasıyla:
  ayarlar.py     eşikler, çalışma alanı, dosya yolları
  cografya.py    haversine mesafe, km dönüşümü
  on_isleme.py   ADIM 1 · temizleme, Mc, öznitelik türetme
  artci.py       ADIM 2 · Gardner-Knopoff ile ana şok / artçı ayrımı
  kumeleme.py    ADIM 3 · DBSCAN ve K-Means, silhouette
  kurallar.py    ADIM 4 · FP-Growth ile birliktelik kuralları
  hesapla.py     adımları sırayla çalıştıran zincir
  canli.py       Canlı Takip sayfası: bulunan örüntüleri yeni depremlere uygulama
  ilim.py        İlim sayfası: il çevresindeki depremlerin özeti

Kodda ★ ile işaretli satırlar yöntemin kalbidir.
"""
