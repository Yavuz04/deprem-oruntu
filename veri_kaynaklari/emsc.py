"""EMSC FDSN servisinden deprem çekme: yedek katalog ile AFAD arşivi arasındaki boşluğu doldurmak için.

Yedek katalog (USGS + EMSC + ISC) belli bir tarihte biter, AFAD apiv2 ise yalnızca son birkaç günü
verir. Aradaki dönem EMSC'den (seismicportal.eu) M ≥ 3, Türkiye kutusu için çekilir.

Çekilen boşluk verisi, hangi aralığı kapsadığını yazan küçük bir JSON ile birlikte saklanır;
aynı aralık tekrar istendiğinde servise gidilmez.
"""
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

from analiz import ayarlar as C

URL = "https://www.seismicportal.eu/fdsnws/event/1/query"
MIN_MAG = 3.0
TIMEOUT = 60
PAGE = 5000                       # bir istekte en fazla kayıt; dolarsa aralık ikiye bölünür
EARTHQUAKE_TYPES = {"ke", "se", ""}   # bilinen / şüpheli deprem (patlama, taş ocağı vb. alınmaz)
COLS = ["source_event_id", "time_utc", "latitude", "longitude", "depth_km", "magnitude", "mag_type", "source"]


class EmscError(RuntimeError):
    pass


def _ssl_context() -> ssl.SSLContext:
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLS}).astype(
        {"time_utc": "datetime64[ns, UTC]", "latitude": float, "longitude": float,
         "depth_km": float, "magnitude": float})


def _query(start: datetime, end: datetime, minmag: float) -> list[dict]:
    params = {"format": "json", "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
              "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"), "minmag": minmag,
              "minlat": C.LAT_MIN, "maxlat": C.LAT_MAX, "minlon": C.LON_MIN, "maxlon": C.LON_MAX,
              "limit": PAGE, "orderby": "time-asc"}
    req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "deprem-oruntu", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT, context=_ssl_context()) as r:
            if r.status == 204:            # FDSN: aralıkta olay yok
                return []
            body = r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 204:
            return []
        raise EmscError(f"EMSC servisi hata döndürdü: HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError) as e:
        raise EmscError(f"EMSC servisine ulaşılamadı: {e}") from e
    if not body.strip():
        return []
    try:
        feats = json.loads(body).get("features", [])
    except json.JSONDecodeError as e:
        raise EmscError(f"EMSC yanıtı okunamadı: {e}") from e
    if len(feats) >= PAGE:                 # sayfa doldu: aralığı bölüp tekrar iste
        mid = start + (end - start) / 2
        return _query(start, mid, minmag) + _query(mid, end, minmag)
    return feats


def fetch(start: datetime, end: datetime, minmag: float = MIN_MAG) -> pd.DataFrame:
    """[start, end] (UTC, tz'siz) aralığındaki depremler, projenin ortak şemasında."""
    rows = []
    for f in _query(start, end, minmag):
        p = f.get("properties", {})
        if str(p.get("evtype") or "").lower() not in EARTHQUAKE_TYPES:
            continue
        rows.append({"source_event_id": f"quakeml:eu.emsc/event/{p.get('unid') or f.get('id')}",
                     "time_utc": p.get("time"), "latitude": p.get("lat"), "longitude": p.get("lon"),
                     "depth_km": p.get("depth"), "magnitude": p.get("mag"),
                     "mag_type": str(p.get("magtype") or "bilinmiyor").lower(), "source": "emsc"})
    if not rows:
        return _empty()
    df = pd.DataFrame(rows)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
    for c in ["latitude", "longitude", "depth_km", "magnitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["time_utc", "latitude", "longitude", "magnitude"])
    return df.drop_duplicates("source_event_id").sort_values("time_utc").reset_index(drop=True)[COLS]


# ---------------------------------------------------------------- boşluk önbelleği
def _covers(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    meta = path.with_suffix(".json")
    if not (path.exists() and meta.exists()):
        return False
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
        return pd.Timestamp(m["start"]) <= start and pd.Timestamp(m["end"]) >= end
    except Exception:
        return False


def gap(start: pd.Timestamp, end: pd.Timestamp, path: Path, fallback: Path | None = None) -> pd.DataFrame:
    """(start, end) aralığındaki EMSC depremleri. Önce `path`, sonra `fallback` dosyasına bakılır;
    ikisi de aralığı kapsamıyorsa servisten çekilip `fallback` (yoksa `path`) dosyasına yazılır.
    Servise ulaşılamazsa EmscError."""
    start, end = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
    src = next((p for p in (path, fallback) if p is not None and _covers(p, start, end)), None)
    if src is None:
        df = fetch(start.tz_localize(None).to_pydatetime(), end.tz_localize(None).to_pydatetime())
        src = fallback or path
        src.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(src, index=False)
        src.with_suffix(".json").write_text(json.dumps(
            {"start": start.isoformat(), "end": end.isoformat(), "kayit": len(df),
             "cekilme": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "kaynak": URL},
            ensure_ascii=False, indent=2), encoding="utf-8")
    df = pd.read_parquet(src)
    return df[(df["time_utc"] > start) & (df["time_utc"] < end)].reset_index(drop=True)
