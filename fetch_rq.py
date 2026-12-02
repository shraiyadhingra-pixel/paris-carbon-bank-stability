"""Fallback download of the WGI Regulatory Quality estimate (RQ.EST) -> data/raw/rq.csv.

Uses only the Python standard library. Run from the project folder:  python fetch_rq.py
Then run build_data.py again.
"""
import csv
import json
import os
import time
import urllib.request

URLS = [
    # WGI is mirrored inside the WDI database under the GOV_WGI_ prefix
    "https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_RQ.EST?date=2010:2023&format=json&per_page=20000",
    "https://api.worldbank.org/v2/country/all/indicator/GOV_WGI_RQ.EST?format=json&per_page=20000",
    "https://api.worldbank.org/v2/country/all/indicator/RQ.EST?source=3&date=2010:2023&format=json&per_page=20000",
]


def fetch(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def rows_from(payload):
    # World Bank API returns [metadata, records]; an error comes back as a one-item list with a message
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        raise ValueError(f"unexpected response: {str(payload)[:200]}")
    out = []
    dropped = 0
    for rec in payload[1]:
        iso3 = rec.get("countryiso3code") or ""
        cid = (rec.get("country") or {}).get("id") or ""
        if len(iso3) != 3 and len(cid) == 3:  # fall back to the country id when it is an ISO3 code
            iso3 = cid
        val = rec.get("value")
        if val is None:
            continue
        if len(iso3) == 3:
            out.append((iso3, int(rec["date"]), float(val)))
        else:
            dropped += 1  # territories and some groups come without an ISO3 code
    rows_from.dropped = dropped
    return out


def main() -> None:
    rows = None
    for attempt in range(3):
        for url in URLS:
            try:
                rows = rows_from(fetch(url))
                if rows:
                    break
            except Exception as e:  # noqa: BLE001
                print(f"  attempt {attempt + 1} failed for {url[:70]}...: {e}")
                time.sleep(3)
        if rows:
            break
    if not rows:
        raise SystemExit("Could not fetch RQ.EST. Use the manual DataBank download instead (see the instructions).")
    os.makedirs(os.path.join("data", "raw"), exist_ok=True)
    path = os.path.join("data", "raw", "rq.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iso3", "year", "value"])
        w.writerows(sorted(rows))
    print(f"Rows dropped for lacking an ISO3 code: {getattr(rows_from, 'dropped', 'n/a')}")
    print(f"Saved {len(rows)} rows ({len({r[0] for r in rows})} economies, years {min(r[1] for r in rows)}-{max(r[1] for r in rows)}) to {path}")


if __name__ == "__main__":
    main()
