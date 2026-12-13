# Türkiye Deprem Verisinden Örüntü Madenciliği

Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde üç tür
örüntü arayan etkileşimli bir Streamlit sitesi. Verinin büyük kısmı hazır birleşik bir USGS + EMSC + ISC
kataloğundan gelir; son dönem **AFAD'dan canlı** eklenir (ayrıntı: [Veri](#veri)).

1. **Mekânsal kümeleme:** DBSCAN (haversine mesafe) ile deprem bölgeleri, K-Means ile karşılaştırma
2. **Artçı analizi:** Gardner-Knopoff ile ana şok/artçı ayrımı, günlük artçı azalışı, büyüklüğe göre artçı sayısı
3. **Birliktelik kuralları:** Ana şok özelliklerinden FP-Growth ile kural çıkarma, mevsim / gün dilimi karşılaştırması

**Canlı site:** https://deprem-oruntu.streamlit.app

## Kurulum ve çalıştırma

Python 3.10 veya üstü gerekir.

```bash
cd deprem-oruntu
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır.

## Canlı veri nasıl çalışıyor?

1. **Arşiv repoda:** AFAD apiv2 yalnızca son birkaç günü verdiği için AFAD arşivi
   (`data/raw/afad_arsiv.parquet`) repoda tutulur. GitHub Actions (`.github/workflows/afad-arsiv.yml`) her gün
   06:17 TSİ'de `python -m veri_kaynaklari.afad` ile arşive yeni depremleri ekler ve değişikliği commit'ler. Actions
   sekmesinden **Run workflow** ile elle de çalıştırılabilir.
2. **Site açılışı:** Site repodaki arşivi `data/cache/` altındaki çalışma kopyasına alır (repo dosyasına hiç
   yazmaz). Ardından en fazla 10 dakikada bir AFAD'a "son kayıttan beri yeni deprem var mı?" diye sorar,
   yenileri arşive ekler ve tüm analizleri (ön işleme, artçı ayrıştırma, kümeleme, kurallar) güncel veriyle
   yeniden hesaplar (birkaç saniye). Kenar çubuğundaki **Şimdi güncelle** düğmesi beklemeden sorar.
3. **Canlı Takip sayfası:** Dakikada bir AFAD'dan son depremleri çeker. Her depremin hangi deprem bölgesine
   düştüğünü, yakın zamandaki daha büyük bir depremin artçısı olup olmadığını ve büyükse geçmiş örüntülere göre
   kaç artçı beklenebileceğini gösterir.
4. **İlim sayfası:** Seçilen ilin merkezine 25/50/100 km'den yakın depremleri özetler: son 24 saat ve 7 gün
   AFAD'dan canlı, son 30 gün ve 1 yıl katalogdan; harita, 1990'dan beri M4+/M5+/M6+ sayıları, en büyük 5 deprem,
   düştüğü DBSCAN bölgeleri ve yıllara göre sayılar. Seçilen il bağlantıda durur (ör. `?il=Bolu`). Geçmiş verinin
   özetidir, tahmin veya risk değeri değildir.
5. **AFAD'a ulaşılamazsa** site çökmez: projeyle gelen yedek katalogla açılır, kenar çubuğunda "Yedek veri" yazar
   ve birkaç dakika sonra AFAD'ı tekrar dener.

Bağlantıyı siteyi açmadan test etmek için:

```bash
python -m veri_kaynaklari.afad --test   # AFAD'a bağlanır, saat dilimini tespit eder, son 24 saati yazdırır
python -m veri_kaynaklari.afad          # arşivi kurar (yoksa) veya günceller
```

Ayarlar (ortam değişkeni):

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `DATA_MODE` | `canli` | `cevrimdisi` yapılırsa AFAD'a hiç bağlanılmaz, yedek veri kullanılır |
| `UPDATE_MINUTES` | `10` | AFAD'a en fazla kaç dakikada bir sorulacağı |
| `AFAD_SSL` | açık | `kapali` yapılırsa yalnızca AFAD isteklerinde sertifika doğrulaması kapatılır (son çare, önerilmez) |

AFAD bağlantısında sertifikalar `truststore` paketiyle Windows sertifika deposundan doğrulanır. Windows eksik
kök sertifikaları (ör. AFAD'ın kullandığı GlobalSign Root R46) gerektiğinde kendisi indirir; Python'un yerleşik
`ssl` modülü bunu yapmadığı için `CERTIFICATE_VERIFY_FAILED, self-signed certificate in certificate chain`
hatası alınabiliyordu.

AFAD'ın `apiv2/event/filter` servisi herkese açık ama resmi bir kullanım belgesi yok; parametreleri ileride
değişebilir. Servisin tarihleri UTC mi Türkiye saati mi verdiği, 6 Şubat 2023 Pazarcık depreminin saatine
bakılarak otomatik tespit edilir.

## Veri

Analiz kataloğu üç parçadan birleştirilir, sitede kaynak satırı da buna göre yazılır:

- **Eski dönem:** aşağıdaki yedek katalog (bittiği tarihe kadar).
- **Boşluk:** yedek katalogun bittiği tarih ile AFAD arşivinin başladığı tarih arası EMSC FDSN servisinden
  (seismicportal.eu, M ≥ 3, Türkiye kutusu) çekilir ve `data/raw/emsc_bosluk.parquet` dosyasında saklanır
  (kapsadığı aralık `emsc_bosluk.json` içinde). Aralık zaten kapsanıyorsa servise tekrar gidilmez.
- **Canlı:** AFAD Deprem Dairesi Başkanlığı, deprem.afad.gov.tr.
- **Yedek:** `data/raw/katalog_1990_2026.parquet`, USGS + EMSC + ISC kayıtlarının birleştirilip tekrarlardan
  arındırıldığı Türkiye kataloğu (84.080 olay, 1990–2026). Kaynak:
  [github.com/Ayberkrk/turkiye-deprem-verisi](https://github.com/Ayberkrk/turkiye-deprem-verisi) (kod MIT; veri
  katmanları kaynağına göre USGS kamu malı, EMSC/ISC atıf zorunlu, akademik kullanım). Bunun işlenmiş hali
  `data/processed/` içindedir; ön işleme ayarlarını değiştirirsen `python -m analiz.hesapla` ile yeniden üret.

## Proje yapısı

```
app.py                     Giriş noktası: menüyü kurar, seçilen sayfayı çalıştırır

analiz/                    ★ VERİ MADENCİLİĞİ KODU (sunumda anlatılacak kısım)
  ayarlar.py                 eşikler, çalışma alanı, dosya yolları, il koordinatları
  cografya.py                haversine mesafe, km dönüşümü, en yakın yer
  on_isleme.py               ADIM 1 · temizleme, Mc, öznitelik türetme / ayrıklaştırma
  artci.py                   ADIM 2 · Gardner-Knopoff ile ana şok / artçı ayrımı
  kumeleme.py                ADIM 3 · DBSCAN, K-Means, silhouette, k-mesafe
  kurallar.py                ADIM 4 · FP-Growth, destek / güven / lift
  hesapla.py                 adımları sırayla çalıştıran zincir (+ yedek veriyi üretir)
  canli.py                   Canlı Takip: bulunan örüntüleri yeni depremlere uygulama
  ilim.py                    İlim sayfası: il çevresindeki depremlerin özeti

veri_kaynaklari/           Veriyi internetten getirir (analiz yapmaz)
  afad.py                    AFAD'dan canlı veri, arşivin güncel tutulması
  emsc.py                    eski katalog ile AFAD arşivi arasındaki boşluk (EMSC)

arayuz/                    Sitenin görünümü
  veri_yukleme.py            load_all(): bütün sayfalar veriyi buradan alır
  gorunum.py                 Türkçe sayı biçimi, grafik stili, harita, sayfa parçaları
  tema.py                    koyu / açık tema renkleri ve tema düğmesi
  style.css, style-light.css

sayfalar/                  Sitenin sayfaları (yalnızca gösterir; hesaplar analiz/ içinde)
  genel_bakis.py  canli.py  ilim.py  veri_on_isleme.py
  kumeleme.py  artci.py  kurallar.py  bulgular.py

data/raw/                  ham katalog ve AFAD arşivi
data/processed/            AFAD'a ulaşılamazsa açılan hazır sonuçlar
```

Kural: **hesap `analiz/` içinde, gösterim `sayfalar/` içinde.** Örneğin `sayfalar/kumeleme.py` ayarları alır,
`analiz/kumeleme.py` içindeki `run_dbscan()` fonksiyonunu çağırır ve sonucu haritada gösterir.

## Kod rehberi (sunum için)

Veri `analiz/hesapla.py` içindeki `run_pipeline()` fonksiyonunda sırayla şu adımlardan geçer. Kodda **★** ile
işaretli satırlar yöntemin kalbidir; dosyada "★" diye aratınca bulunur.

| Soru | Dosya · fonksiyon |
|---|---|
| Veri nasıl temizlendi? Tekrar eden kayıtlar nasıl bulundu? | `analiz/on_isleme.py` · `preprocess()`, `_flag_duplicates()` |
| Mc nedir, nasıl hesaplandı? | `analiz/on_isleme.py` · `magnitude_of_completeness()` |
| Sürekli değerler nasıl kategoriye çevrildi? | `analiz/on_isleme.py` · `preprocess()` içindeki 3. bölüm (`pd.cut`) |
| Artçılar nasıl ayrıldı? | `analiz/artci.py` · `gk_window()`, `gardner_knopoff()` |
| DBSCAN'de mesafe nasıl ölçüldü, eps nasıl verildi? | `analiz/kumeleme.py` · `run_dbscan()` |
| eps nasıl seçildi? | `analiz/kumeleme.py` · `k_distance()` |
| K-Means neden km'ye çevrilmiş koordinat kullanıyor? | `analiz/cografya.py` · `to_xy_km()` |
| Kümeler nasıl değerlendirildi / isimlendirildi? | `analiz/kumeleme.py` · `silhouette()`, `name_clusters()` |
| Sepetler (transaction) nasıl oluşturuldu? | `analiz/kurallar.py` · `build_transactions()` |
| FP-Growth ve kurallar nasıl çıkarıldı? | `analiz/kurallar.py` · `mine_rules()`, `drop_redundant()` |
| Destek / güven / lift elle nasıl hesaplanır? | `analiz/kurallar.py` · `rule_measures()` |
| Canlı veri nereden, ne sıklıkla geliyor? | `arayuz/veri_yukleme.py` · `load_all()`, `veri_kaynaklari/afad.py` |

## İnternette yayınlama (Streamlit Community Cloud, ücretsiz)

1. Projeyi GitHub'a yükle (`data/` klasörü dahil).
2. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabınla giriş yap.
3. "Create app" → depoyu seç → ana dosya `app.py` → Deploy.

Not: Streamlit Cloud sunucuları yurt dışındadır. AFAD yurt dışı bağlantıları engellerse site yedek veriyle
açılır (kenar çubuğunda görünür). Bu durumda site yerelde ya da Türkiye'deki bir sunucuda çalıştırılabilir.

## Yöntem kaynakları

- Gardner, J. K. & Knopoff, L. (1974). *Is the sequence of earthquakes in Southern California, with aftershocks
  removed, Poissonian?* BSSA 64(5).
- Wiemer, S. & Wyss, M. (2000). Mc için maksimum eğrilik yöntemi.
- Ester, M. vd. (1996). DBSCAN. KDD-96.
- Han, J., Pei, J. & Yin, Y. (2000). FP-Growth. SIGMOD.
