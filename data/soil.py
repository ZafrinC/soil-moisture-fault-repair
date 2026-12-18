"""Surface soil texture at a station from USDA SSURGO (Soil Data Access).

USCRN does not publish soil texture, so the shallowest MINERAL horizon of the
dominant map-unit component (sand / silt / clay %) at the station coordinates is
used to describe and contrast stations. Organic O horizons (stored as 0/0/0) are
skipped. If the point has no mineral soil (e.g. a water map unit, since USCRN
coordinates are rounded to 0.01 deg ~ 1 km), points on rings of 250-1500 m are
tried and the distance is recorded; otherwise the texture is "unavailable". Results are cached in data/cache/soil_sda.json.
Only public station coordinates are sent.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/cache/soil_sda.json"
URL = "https://SDMDataAccess.sc.egov.usda.gov/Tabular/post.rest"

QUERY = """SELECT c.cokey, mu.muname, c.compname, c.comppct_r, ch.hzname, ch.hzdept_r,
       ch.sandtotal_r, ch.silttotal_r, ch.claytotal_r
FROM SDA_Get_Mukey_from_intersection_with_WktWgs84('point({lon} {lat})') AS m
JOIN mapunit mu ON mu.mukey = m.mukey
JOIN component c ON c.mukey = mu.mukey
JOIN chorizon ch ON ch.cokey = c.cokey
ORDER BY c.comppct_r DESC, ch.hzdept_r"""

# Search rings (m) used when the station point has no mineral soil record (e.g. the
# 0.01-degree USCRN coordinates fall on a water map unit).
RINGS_M = [0, 250, 500, 1000, 1500]


def _query(lat: float, lon: float) -> list[dict]:
    r = requests.post(URL, json={"query": QUERY.format(lon=lon, lat=lat),
                                 "format": "JSON+COLUMNNAME"}, timeout=60)
    r.raise_for_status()
    tab = r.json().get("Table", [])
    return [dict(zip(tab[0], row)) for row in tab[1:]] if len(tab) > 1 else []


def _first_mineral(rows: list[dict]) -> dict | None:
    """Shallowest mineral horizon of the dominant component that has one.
    Organic horizons (O*) carry sand = silt = clay = 0 in SSURGO and are skipped."""
    for row in rows:
        try:
            sand, silt, clay = (float(row[k]) for k in ("sandtotal_r", "silttotal_r", "claytotal_r"))
        except (TypeError, ValueError):
            continue
        if str(row.get("hzname") or "").upper().startswith("O") or sand + silt + clay < 90:
            continue
        return {**row, "sand": sand, "silt": silt, "clay": clay}
    return None


def usda_texture(sand: float, clay: float) -> str:
    """USDA texture-triangle class from sand and clay percent."""
    silt = 100 - sand - clay
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 1.5 * clay < 30:
        return "loamy sand"
    if (7 <= clay < 20 and sand > 52 and silt + 2 * clay >= 30) or (clay < 7 and silt < 50 and silt + 2 * clay >= 30):
        return "sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "loam"
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12):
        return "silt loam"
    if silt >= 80 and clay < 12:
        return "silt"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "sandy clay loam"
    if 27 <= clay < 40 and 20 < sand <= 45:
        return "clay loam"
    if 27 <= clay < 40 and sand <= 20:
        return "silty clay loam"
    if clay >= 35 and sand > 45:
        return "sandy clay"
    if clay >= 40 and silt >= 40:
        return "silty clay"
    return "clay"


def lookup(wban: str, lat: float, lon: float) -> dict:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if wban in cache and cache[wban].get("soil_rule") == "first-mineral-v2":
        return cache[wban]
    rec = {"soil_source": "unavailable", "soil_rule": "first-mineral-v2", "texture": "unavailable"}
    import math
    done = False
    for ring in RINGS_M:
        dirs = [0] if ring == 0 else range(0, 360, 45)
        for az in dirs:
            dlat = ring * math.cos(math.radians(az)) / 111_320
            dlon = ring * math.sin(math.radians(az)) / (111_320 * math.cos(math.radians(lat)))
            for k in range(3):
                try:
                    hz = _first_mineral(_query(lat + dlat, lon + dlon))
                    break
                except Exception:  # noqa: BLE001
                    hz = None
                    time.sleep(2 + 3 * k)
            if hz:
                rec = {"soil_source": "SSURGO" if ring == 0 else f"SSURGO, nearest mapped point {ring} m",
                       "soil_rule": "first-mineral-v2", "soil_mapunit": hz["muname"],
                       "soil_component": hz["compname"], "soil_horizon": f"{hz['hzname']} from {hz['hzdept_r']} cm",
                       "sand_pct": hz["sand"], "silt_pct": hz["silt"], "clay_pct": hz["clay"],
                       "texture": usda_texture(hz["sand"], hz["clay"])}
                done = True
                break
        if done:
            break
    cache[wban] = rec
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1))
    return rec
