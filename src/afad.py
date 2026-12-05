"""AFAD deprem servisinden canlı veri çekme ve yerel arşivi güncel tutma.

Akış:
  1. İlk çalıştırmada (yerel arşiv yoksa) 1990'dan bugüne yıl yıl veri çekilip
     data/raw/afad_arsiv.parquet dosyasına yazılır (birkaç dakika sürebilir).
  2. Sonraki her güncellemede yalnızca son kayıttan bu yana gelen depremler çekilir
     (artımlı güncelleme) ve arşive eklenir. AFAD sonradan güncellediği depremleri
     aynı eventID ile tekrar gönderdiği için en yeni kayıt tutulur.
  3. AFAD apiv2 yalnızca son birkaç günü verdiği için eski dönem projeyle gelen birleşik
     katalogdan, birleşik katalogun bittiği tarih ile AFAD arşivinin başladığı tarih arasındaki
     boşluk ise EMSC'den (src/emsc.py) tamamlanır. AFAD'a hiç ulaşılamazsa site birleşik
     katalogla çalışır.

Kalıcılık: data/raw/afad_arsiv.parquet repoda tutulur ve her gün GitHub Actions
(.github/workflows/afad-arsiv.yml) tarafından `python -m src.afad` ile güncellenip commit'lenir.
Çalışan site bu dosyaya yazmaz: açılışta onu data/cache/ altındaki çalışma kopyasına katar
(sync_live) ve canlı güncellemeleri o kopyaya yapar. Böylece Streamlit Cloud yeniden
başladığında en fazla bir günlük veri yeniden çekilir ve repo dosyası hiç değişmez.

Servis adresi AFAD_BASE ortam değişkeniyle değiştirilebilir (test için).

SSL: Sertifikalar "truststore" paketiyle işletim sisteminin (Windows'ta Windows sertifika
deposunun) kendi doğrulamasıyla denetlenir. Windows eksik kök sertifikaları (ör. AFAD'ın
kullandığı GlobalSign Root R46) ilk ihtiyaçta kendisi indirir; Python'un yerleşik ssl modülü
bunu tetiklemediği için "self-signed certificate in certificate chain" hatası verebiliyordu.
Kurumsal ağ / antivirüs araya girip yine de hata alınırsa, son çare olarak AFAD_SSL=kapali
ortam değişkeniyle yalnızca AFAD istekleri için sertifika doğrulaması kapatılabilir (önerilmez).
"""
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config as C
from . import emsc

BASE = os.environ.get("AFAD_BASE", "https://deprem.afad.gov.tr").rstrip("/")
FILTER_URL = BASE + "/apiv2/event/filter"
ARCHIVE = C.RAW_DIR / "afad_arsiv.parquet"                  # repoda, Actions günceller
LIVE_ARCHIVE = C.CACHE_DIR / "afad_arsiv_canli.parquet"     # sitenin çalışma kopyası (git dışı)
EMSC_GAP = C.RAW_DIR / "emsc_bosluk.parquet"                # repoda, boşluk dönemi EMSC verisi
EMSC_GAP_CACHE = C.CACHE_DIR / "emsc_bosluk.parquet"        # repodaki boşluğu kapsamıyorsa site buraya çeker
STATE = C.RAW_DIR / "afad_durum.json"
ARCHIVE_MIN_MAG = 3.0           # arşive alınan en küçük büyüklük
START_YEAR = 1990
OVERLAP_HOURS = 48              # artımlı güncellemede geriye dönük tarama (güncellenen kayıtlar için)
TIMEOUT = 60
SSL_VERIFY = os.environ.get("AFAD_SSL", "").strip().lower() not in ("kapali", "kapalı")

_lock = threading.Lock()


class AfadError(RuntimeError):
    pass


class AfadSSLError(AfadError):
    """Sertifika/TLS hatası. Tekrar denemekle düzelmeyeceği için hemen bildirilir."""


# ---------------------------------------------------------------- SSL bağlamı
_ssl_ctx = None


def _ssl_context() -> ssl.SSLContext:
    global _ssl_ctx
    if _ssl_ctx is None:
        if not SSL_VERIFY:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            print("UYARI: AFAD_SSL=kapali, AFAD isteklerinde sertifika doğrulaması kapalı.", file=sys.stderr)
        else:
            try:
                import truststore
                ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            except ImportError:      # paket kurulu değilse Python'un kendi deposuna düş
                ctx = ssl.create_default_context()
        _ssl_ctx = ctx
    return _ssl_ctx


def _ssl_message(e: Exception) -> str:
    return (f"AFAD'a güvenli bağlantı kurulamadı (SSL/sertifika hatası: {e}). "
            "Sertifika zinciri bu bilgisayarda doğrulanamadı. Çözüm: 'pip install -r requirements.txt' "
            "ile truststore paketini kurun; antivirüsün HTTPS taraması veya kurumsal ağ araya giriyorsa "
            "ilgili kök sertifikayı Windows'a ekleyin. Son çare olarak AFAD_SSL=kapali ortam değişkeniyle "
            "AFAD için doğrulama kapatılabilir.")


# ---------------------------------------------------------------- düşük seviye istek
def _get(params: dict, retries: int = 3) -> list[dict]:
    url = FILTER_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "deprem-oruntu-ogrenci-projesi",
                                               "Accept": "application/json"})
    last = None
    for attempt in range(retries):
        try:
            # 302 yönlendirmeleri otomatik izlenir (aynı SSL bağlamıyla)
            with urllib.request.urlopen(req, timeout=TIMEOUT, context=_ssl_context()) as r:
                body = r.read().decode("utf-8")
            data = json.loads(body) if body.strip() else []
            if isinstance(data, dict):           # bazı sürümler {"result": [...]} döndürebilir
                data = data.get("result") or data.get("data") or []
            return data
        except ssl.SSLError as e:                     # okuma sırasında doğrudan gelebilir
            raise AfadSSLError(_ssl_message(e)) from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            if isinstance(getattr(e, "reason", None), ssl.SSLError):   # urlopen SSL hatasını URLError'a sarar
                raise AfadSSLError(_ssl_message(e.reason)) from e
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise AfadError(f"AFAD servisine ulaşılamadı: {last}")


def _fmt(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def fetch(start: datetime, end: datetime, minmag: float = ARCHIVE_MIN_MAG, bbox: bool = True) -> pd.DataFrame:
    """[start, end] (UTC) aralığındaki depremler. AFAD yerel saat kullanıyorsa sorgu saatleri çevrilir."""
    if time_zone() == "Europe/Istanbul":
        conv = lambda t: pd.Timestamp(t).tz_localize("UTC").tz_convert("Europe/Istanbul").tz_localize(None)
        start, end = conv(start), conv(end)
    p = {"start": _fmt(start), "end": _fmt(end), "minmag": minmag, "orderby": "timedesc",
         "limit": 100000, "format": "json"}
    if bbox:
        p.update(minlat=C.LAT_MIN, maxlat=C.LAT_MAX, minlon=C.LON_MIN, maxlon=C.LON_MAX)
    return normalize(pd.DataFrame(_get(p)))


# ---------------------------------------------------------------- şema dönüşümü
def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """AFAD JSON kayıtlarını projenin ortak şemasına çevirir. Sayısal alanlar metin gelebilir."""
    cols = ["source_event_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude",
            "mag_type", "source", "yer", "il", "ilce"]
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols}).astype(
            {"time_utc": "datetime64[ns, UTC]", "latitude": float, "longitude": float,
             "depth_km": float, "magnitude": float})
    low = {c.lower(): c for c in df.columns}
    g = lambda *names, default=None: next((df[low[n]] for n in names if n in low), default)

    out = pd.DataFrame()
    out["source_event_id"] = g("eventid", "id").astype(str)
    t = pd.to_datetime(g("date", "time"), errors="coerce")
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    if time_zone() == "Europe/Istanbul":
        t = t.dt.tz_localize("Europe/Istanbul", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    else:
        t = t.dt.tz_localize("UTC")
    out["time_utc"] = t
    out["latitude"] = pd.to_numeric(g("latitude"), errors="coerce")
    out["longitude"] = pd.to_numeric(g("longitude"), errors="coerce")
    out["depth_km"] = pd.to_numeric(g("depth"), errors="coerce")
    out["magnitude"] = pd.to_numeric(g("magnitude"), errors="coerce")
    mt = g("type", "magtype")
    out["mag_type"] = mt.astype(str).str.lower() if mt is not None else "bilinmiyor"
    out["source"] = "afad"
    loc = g("location")
    out["yer"] = loc.astype(str) if loc is not None else ""
    prov = g("province")
    out["il"] = prov.astype(str) if prov is not None else ""
    dist = g("district")
    out["ilce"] = dist.astype(str) if dist is not None else ""
    return out.dropna(subset=["time_utc", "latitude", "longitude", "magnitude"])


# ---------------------------------------------------------------- saat dilimi tespiti
_TZ = {"value": None, "gecici": False, "t": 0.0}


def time_zone() -> str:
    """AFAD tarihleri UTC mi Türkiye saati mi? Bilinen bir depremle bir kez kontrol edilir.

    6 Şubat 2023 Pazarcık depremi 01:17 UTC'de (04:17 TSİ) oldu. Servis bu depremi 01:xx
    olarak veriyorsa tarihler UTC'dir, 04:xx olarak veriyorsa Türkiye saatidir.
    """
    if _TZ["value"] and not (_TZ["gecici"] and time.time() - _TZ["t"] > 600):
        return _TZ["value"]
    st = _load_state()
    if st.get("time_zone"):
        _TZ["value"] = st["time_zone"]
        return _TZ["value"]
    try:
        rows = _get({"start": "2023-02-05T20:00:00", "end": "2023-02-06T08:00:00", "minmag": 7.5,
                     "format": "json"}, retries=1)
        hours = [pd.to_datetime(r.get("date") or r.get("Date")).hour for r in rows]
        tz = "Europe/Istanbul" if any(h in (3, 4, 5) for h in hours) else "UTC"
        if not hours:
            tz = "UTC"
        _save_state({"time_zone": tz})
        _TZ.update(value=tz, gecici=False)
    except AfadError:
        # ulaşılamazsa geçici olarak UTC varsayılır; 10 dakika sonra tekrar denenir
        _TZ.update(value="UTC", gecici=True, t=time.time())
    return _TZ["value"]


# ---------------------------------------------------------------- yerel durum dosyası
def _load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(update: dict):
    st = _load_state()
    st.update(update)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status() -> dict:
    return _load_state()


# ---------------------------------------------------------------- arşiv
def _merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return old
    both = pd.concat([old, new], ignore_index=True) if not old.empty else new
    # aynı eventID tekrar gelirse (AFAD güncellemesi) en son çekilen kayıt kalır
    both = both.drop_duplicates(subset=["source_event_id"], keep="last")
    return both.sort_values("time_utc").reset_index(drop=True)


def archive_exists(path=ARCHIVE) -> bool:
    return path.exists()


_synced = {"mtime": None}


def sync_live():
    """Repodaki arşivi sitenin çalışma kopyasına katar. Repo dosyası değiştiyse (ör. git pull) tekrar katar."""
    if not ARCHIVE.exists():
        return
    m = ARCHIVE.stat().st_mtime_ns
    if _synced["mtime"] == m and LIVE_ARCHIVE.exists():
        return
    with _lock:
        seed = pd.read_parquet(ARCHIVE)
        live = pd.read_parquet(LIVE_ARCHIVE) if LIVE_ARCHIVE.exists() else pd.DataFrame()
        merged = _merge(seed, live)
        if live.empty or len(merged) != len(live):
            LIVE_ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
            merged.to_parquet(LIVE_ARCHIVE, index=False)
    _synced["mtime"] = m


def backfill(progress=None, path=ARCHIVE) -> pd.DataFrame:
    """İlk kurulum: START_YEAR'dan bugüne yıl yıl çeker. progress(oran, mesaj) ile ilerleme bildirir."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    _get({"start": _fmt(now - timedelta(hours=1)), "end": _fmt(now), "minmag": 9, "format": "json"},
         retries=1)  # hızlı bağlantı kontrolü: ulaşılamıyorsa hemen AfadError
    years = list(range(START_YEAR, now.year + 1))
    parts, empty_years = [], []
    for i, y in enumerate(years):
        a, b = datetime(y, 1, 1), min(datetime(y + 1, 1, 1), now)
        if progress:
            progress(i / len(years), f"AFAD'dan {y} yılı çekiliyor...")
        try:
            part = fetch(a, b)
        except AfadSSLError:
            raise
        except AfadError:
            # büyük yıllar tek istekte zaman aşımına uğrarsa aylara böl
            months = pd.date_range(a, b, freq="MS").to_pydatetime().tolist() + [b]
            sub = [fetch(m1, m2) for m1, m2 in zip(months[:-1], months[1:])]
            part = pd.concat(sub, ignore_index=True)
        (parts if not part.empty else empty_years).append(part if not part.empty else y)
        time.sleep(0.3)  # servisi yormamak için
    if not parts:
        raise AfadError("AFAD hiç kayıt döndürmedi.")
    df = _merge(pd.DataFrame(), pd.concat(parts, ignore_index=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        df.to_parquet(path, index=False)
    _save_state({"ilk_kurulum": _now_iso(),
                 "son_guncelleme": _now_iso(),
                 "afad_ilk_olay": str(df["time_utc"].min()),
                 "bos_yillar": [y for y in empty_years if isinstance(y, int)]})
    if progress:
        progress(1.0, "Tamamlandı")
    return df


def _changed(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """İki arşiv içerik olarak farklı mı? (zaman sütununun birimi us/ns farklı olabilir, ona bakılmaz)"""
    if len(old) != len(new) or list(old.columns) != list(new.columns):
        return True
    try:
        a = old.reset_index(drop=True)
        b = new.reset_index(drop=True).astype(a.dtypes.to_dict())
        return not a.equals(b)
    except (TypeError, ValueError):
        return True


def update(path=ARCHIVE) -> dict:
    """Artımlı güncelleme: son kayıttan bu yana gelen depremleri ekler. Kaç yeni deprem geldiğini döndürür."""
    with _lock:
        old = pd.read_parquet(path)
    last = old["time_utc"].max().tz_convert("UTC").tz_localize(None)
    start = last - timedelta(hours=OVERLAP_HOURS)
    now = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=5)
    new = fetch(start, now)
    n_before = len(old)
    merged = _merge(old, new)
    # Yalnızca gerçekten değiştiyse yaz: site analizleri dosyanın değişme zamanına göre yeniden hesaplıyor,
    # gereksiz yazma her 10 dakikada bir tüm analizin boşuna baştan yapılmasına yol açıyordu.
    if _changed(old, merged):
        with _lock:
            merged.to_parquet(path, index=False)
    info = {"son_guncelleme": _now_iso(),
            "son_yeni_kayit": int(len(merged) - n_before)}
    _save_state(info)
    return info


def _d(t) -> str:
    return pd.Timestamp(t).tz_convert("Europe/Istanbul").strftime("%d.%m.%Y")


def load_catalog(path=ARCHIVE, gap_cache=None) -> tuple[pd.DataFrame, str]:
    """Analizde kullanılacak katalog: birleşik katalog (eski dönem) + EMSC (boşluk) + AFAD (canlı).

    gap_cache verilirse ve repodaki EMSC dosyası boşluğu kapsamıyorsa EMSC verisi oraya çekilir
    (site bunu kullanır; repo dosyasını yalnızca `python -m src.afad` yazar).
    """
    with _lock:
        afad = pd.read_parquet(path)
    first = afad["time_utc"].min()
    base_cols = ["source_event_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude", "mag_type", "source"]
    if not (first > pd.Timestamp(f"{START_YEAR + 1}-01-01", tz="UTC") and C.DEFAULT_RAW.exists()):
        return afad.sort_values("time_utc").reset_index(drop=True), "AFAD (deprem.afad.gov.tr, canlı)"

    old = pd.read_parquet(C.DEFAULT_RAW)
    old = old[old["time_utc"] < first][base_cols]
    cat_end = old["time_utc"].max()
    parts = [old]
    name = f"USGS + EMSC + ISC birleşik katalog (→ {_d(cat_end)})"
    if first - cat_end > pd.Timedelta(hours=1):
        try:
            g = emsc.gap(cat_end, first, EMSC_GAP, fallback=gap_cache)
            parts.append(g)
            name += f" + EMSC ({_d(cat_end)} → {_d(first)}; {len(g)} deprem)"   # virgül değil: source_note virgülü noktaya çevirir
        except emsc.EmscError:
            name += f" + eksik dönem ({_d(cat_end)} → {_d(first)}; EMSC'ye ulaşılamadı)"
    parts.append(afad)
    name += f" + AFAD canlı ({_d(first)} →)"
    df = pd.concat(parts, ignore_index=True)
    return df.sort_values("time_utc").reset_index(drop=True), name


def recent(hours: int = 48, minmag: float = 1.5) -> pd.DataFrame:
    """Canlı Takip sayfası için son depremler (arşive yazılmaz)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=5)
    return fetch(now - timedelta(hours=hours), now, minmag=minmag, bbox=False)


if __name__ == "__main__":
    import argparse
    sys.stdout.reconfigure(encoding="utf-8")     # Windows'ta çıktı yönlendirilince cp1254 "→" yazamıyor
    ap = argparse.ArgumentParser(description="AFAD arşivini kur veya güncelle")
    ap.add_argument("--test", action="store_true", help="Sadece bağlantıyı ve saat dilimini test et")
    a = ap.parse_args()
    if a.test:
        print("Saat dilimi:", time_zone())
        r = recent(24, 0)
        print(f"Son 24 saatte {len(r)} deprem. En yenisi:")
        print(r.sort_values("time_utc").tail(5).to_string())
    else:
        if archive_exists():
            print(update())
        else:
            df = backfill(lambda p, m: print(f"%{p * 100:3.0f}  {m}"))
            print(f"{len(df)} deprem arşivlendi → {ARCHIVE}")
        # boşluk dönemi EMSC verisini de repoya yazar (aralık zaten kapsanıyorsa servise gidilmez)
        cat, name = load_catalog()
        print(f"Katalog: {name} · toplam {len(cat)} kayıt")
