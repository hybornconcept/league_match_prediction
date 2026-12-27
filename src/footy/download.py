"""Download the raw CSV for every league and season into data/raw/<season>/<div>.csv."""

import time
from pathlib import Path

import requests

from footy import config

HEADERS = {"User-Agent": "footy-predictor personal portfolio project"}


def raw_path(season: str, div: str) -> Path:
    return config.RAW_DIR / season / f"{div}.csv"


def download_one(season: str, div: str, force: bool = False) -> bool:
    """Fetch one file. Returns True if it hit the network, False if cached."""
    path = raw_path(season, div)
    if path.exists() and not force:
        return False

    url = config.BASE_URL.format(season=season, div=div)
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()

    # Guard against an HTML error page saved as a CSV.
    if b"Div" not in response.content[:200]:
        raise ValueError(f"{url} did not return a CSV (first bytes: {response.content[:60]!r})")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return True


def download_all(force_all: bool = False) -> None:
    """Download everything missing. The current season is always refreshed."""
    for season in config.ALL_SEASONS:
        for div in config.LEAGUES:
            force = force_all or season == config.CURRENT_SEASON
            try:
                fetched = download_one(season, div, force=force)
            except (requests.HTTPError, ValueError) as exc:
                # Early in a new season the file may not be published yet.
                if season != config.CURRENT_SEASON or time.localtime().tm_mon not in (7, 8):
                    raise
                print(f"{season} {div:<3} not published yet ({exc})")
                continue
            status = "downloaded" if fetched else "cached"
            print(f"{season} {div:<3} {status}")
            if fetched:
                time.sleep(config.REQUEST_DELAY_SECONDS)
