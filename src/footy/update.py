"""Incremental refresh: the cleaned parquet is the history; only newer season files are fetched."""

import time

import pandas as pd
import requests

from footy import config
from footy.clean import clean, save_matches
from footy.download import download_all, download_one, raw_path
from footy.merge import merge_files, merge_raw

LOOKBACK = pd.Timedelta(days=7)  # re-read the last week: late results and corrections


def seasons_since(day: pd.Timestamp) -> list[str]:
    first = int(config.season_code(day)[:2])
    last = int(config.CURRENT_SEASON[:2])
    return [f"{y:02d}{y + 1:02d}" for y in range(first, last + 1)]


def update() -> pd.DataFrame:
    """Bring matches.parquet up to date and return it. Full build only if it does not exist."""
    if not config.MATCHES_PATH.exists():
        print("no cleaned parquet yet: building every season once")
        download_all()
        return clean(merge_raw())

    history = pd.read_parquet(config.MATCHES_PATH)
    last = history.groupby("div")["match_date"].max()
    paths, wanted = [], []
    for div in config.LEAGUES:
        since = last[div] - LOOKBACK
        print(f"{div:<3} latest match on file {last[div]:%d %b %Y}")
        for season in seasons_since(since):
            try:
                download_one(season, div, force=True)
            except (requests.HTTPError, ValueError) as exc:
                # July/August: the new season's file may not be published yet.
                if season != config.CURRENT_SEASON or pd.Timestamp.today().month not in (7, 8):
                    raise
                print(f"{season} {div:<3} not published yet ({exc})")
                continue
            print(f"{season} {div:<3} downloaded")
            paths.append(raw_path(season, div))
            wanted.append((season, div))
            time.sleep(config.REQUEST_DELAY_SECONDS)
    if not paths:
        return history

    fresh = clean(merge_files(paths), save=False)
    old_counts = history.groupby(["season_code", "div"]).size()
    new_counts = fresh.groupby(["season_code", "div"]).size()
    for key in wanted:
        if new_counts.get(key, 0) < old_counts.get(key, 0):
            raise ValueError(f"{key}: the download has fewer matches than already on file; nothing saved")

    replaced = pd.MultiIndex.from_frame(history[["season_code", "div"]].astype(str)).isin(wanted)
    fresh = fresh.astype(history.dtypes.to_dict())
    merged = pd.concat([history[~replaced], fresh], ignore_index=True)
    merged = merged.sort_values(["match_date", "div", "home_team_id"], ignore_index=True)
    print(f"{len(merged) - len(history)} new matches")
    save_matches(merged)
    return merged
