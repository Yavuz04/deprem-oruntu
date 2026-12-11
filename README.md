# Türkiye Deprem Verisinden Örüntü Madenciliği

Türkiye ve yakın çevresinde 1990'dan bu yana kaydedilen depremlerde üç tür
örüntü arayan etkileşimli bir Streamlit sitesi. Verinin büyük kısmı hazır birleşik bir USGS + EMSC + ISC
kataloğundan gelir; son dönem **AFAD'dan canlı** eklenir (ayrıntı: [Veri](#veri)).

1. **Mekânsal kümeleme:** DBSCAN (haversine mesafe) ile deprem bölgeleri, K-Means ile karşılaştırma
2. **Artçı analizi:** Gardner-Knopoff ile ana şok/artçı ayrımı, Omori, Båth ve üretkenlik yasaları
3. **Birliktelik kuralları:** Ana şok özelliklerinden FP-Growth ile kural çıkarma, ki-kare ile doğrulama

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
   06:17 TSİ'de `python -m src.afad` ile arşive yeni depremleri ekler ve değişikliği commit'ler. Actions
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
python -m src.afad --test     # AFAD'a bağlanır, saat dilimini tespit eder, son 24 saati yazdırır
python -m src.afad            # arşivi kurar (yoksa) veya günceller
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
  `data/processed/` içindedir; ön işleme ayarlarını değiştirirsen `python -m src.build` ile yeniden üret.

## Proje yapısı

```
app.py                   Streamlit giriş noktası (sayfa menüsü)
views/                   Sitenin sayfaları
  genel_bakis.py           özet, harita, yıllık dağılım
  canli.py                 dakikada bir yenilenen son depremler ve yorumları
  ilim.py                  seçilen il çevresindeki depremlerin özeti (?il=... bağlantısıyla)
  veri_on_isleme.py        temizleme adımları, Mc, b-değeri, derinlik kalitesi
  kumeleme.py              DBSCAN / K-Means, silhouette, k-mesafe grafiği
  artci.py                 deprem inceleme, Omori, Båth, üretkenlik
  kurallar.py              FP-Growth kuralları, ki-kare testi
  bulgular.py              veriden canlı hesaplanan bulgular ve sonuç
src/
  config.py                sabitler, dosya yolları, bölge sınırları, 81 il merkezi
  ilim.py                  İlim sayfasının hesapları (yarıçap içi süzme, çember, yıllık sayılar)
  preprocess.py            temizleme, Mc (maksimum eğrilik), b-değeri (Aki-Utsu), öznitelikler
  decluster.py             Gardner-Knopoff, Omori (en çok olabilirlik), Båth, üretkenlik
  clustering.py            DBSCAN, K-Means, kalite ölçütleri, k-mesafe
  rules.py                 işlem tablosu, FP-Growth, birliktelik kuralları, ki-kare
  geo.py                   haversine, en yakın yer, km izdüşümü
  afad.py                  AFAD istemcisi: ilk kurulum, artımlı güncelleme, saat dilimi tespiti
  pipeline.py              ham katalogdan tüm analiz tablolarına giden zincir
  live.py                  yeni depremleri bölge / artçı / beklenti olarak yorumlama
  build.py                 yedek veri için hesapları yapıp data/processed/ içine yazar
data/raw/                ham katalog
data/processed/          site tarafından okunan hazır dosyalar
```

## İnternette yayınlama (Streamlit Community Cloud, ücretsiz)

1. Projeyi GitHub'a yükle (`data/` klasörü dahil).
2. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabınla giriş yap.
3. "Create app" → depoyu seç → ana dosya `app.py` → Deploy.

Not: Streamlit Cloud sunucuları yurt dışındadır. AFAD yurt dışı bağlantıları engellerse site yedek veriyle
açılır (kenar çubuğunda görünür). Bu durumda site yerelde ya da Türkiye'deki bir sunucuda çalıştırılabilir.

## Yöntem kaynakları

- Gardner, J. K. & Knopoff, L. (1974). *Is the sequence of earthquakes in Southern California, with aftershocks
  removed, Poissonian?* BSSA 64(5).
- Utsu, T. (1961); Ogata, Y. (1983). Değiştirilmiş Omori yasası ve en çok olabilirlik kestirimi.
- Båth, M. (1965). *Lateral inhomogeneities of the upper mantle.* Tectonophysics 2.
- Aki, K. (1965). Maximum likelihood estimate of b in the formula log N = a − bM.
- Wiemer, S. & Wyss, M. (2000). Mc için maksimum eğrilik yöntemi.
- Ester, M. vd. (1996). DBSCAN. KDD-96.
- Han, J., Pei, J. & Yin, Y. (2000). FP-Growth. SIGMOD.
