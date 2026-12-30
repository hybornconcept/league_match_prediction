"""The daily job: scrape -> clean -> validate -> retrain -> predict -> publish.

  python -m matchmodel.daily                 # full run
  python -m matchmodel.daily --skip-download # reuse the cleaned data already on disk
Any failure stops the run before publishing, so the app keeps yesterday's good data.
"""
import argparse
import sys
import time
from pathlib import Path
import pandas as pd
from . import markets, store
from .schedule import load_schedule
from .serve import build_tables
from .train import train

ROOT = Path(__file__).resolve().parents[1]


def ingest():
    sys.path.insert(0, str(ROOT / "src"))
    from footy import config
    from footy.update import update
    from footy.validate import validate

    before = config.MATCHES_PATH.read_bytes() if config.MATCHES_PATH.exists() else None
    matches = update()
    if problems := validate(matches):
        if before:
            config.MATCHES_PATH.write_bytes(before)      # keep the last good file
        raise RuntimeError(f"data failed validation: {problems}")


def run(skip_download=False, root=ROOT, force=False, backfill_venues=False):
    start, root = time.time(), Path(root)
    if not skip_download:
        ingest()
    data = root / "data/processed/matches.parquet"
    matches = pd.read_parquet(data)
    train(data, root, force)
    events, odds = load_schedule(matches, root=root, backfill=backfill_venues)
    today = pd.Timestamp.today().normalize()
    recent = len(events) and (events.match_date >= today - pd.Timedelta(days=7)).any()
    if not skip_download and not recent and today.month not in (6, 7):
        raise RuntimeError("ESPN returned no recent or upcoming fixtures; keeping the last published data")
    results, preds = build_tables(matches, events, odds, root / "models/match_model_v2.joblib")
    now = pd.Timestamp.now(tz="UTC")
    meta = pd.DataFrame([{"updated_utc": now, "last_result": matches.match_date.max(),
                          "matches": len(results), "predictions": len(preds),
                          "venues_found": int(results.venue.notna().sum())}])
    soon = preds[preds.scheduled & (preds.match_date <= pd.Timestamp(now.date()) + pd.Timedelta(days=7))] \
        if len(preds) else preds
    goals, goals_oof = markets.run(matches, preds)
    goals = goals.merge(preds[["league", "home", "away", "match_date", "kickoff_utc", "venue", "scheduled"]],
                        on=["league", "home", "away"])
    store.write({"matches": results, "predictions": preds, "markets": goals, "markets_oof": goals_oof,
                 "oof": pd.read_parquet(root / "data/processed/oof.parquet"), "meta": meta},
                log=soon.assign(predicted_at=now), root=root)
    print(f"done in {time.time() - start:.0f}s: {len(results):,} results, {len(preds):,} predictions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--force-train", action="store_true")
    ap.add_argument("--backfill-venues", action="store_true", help="once: fetch venues for past seasons too")
    a = ap.parse_args()
    run(a.skip_download, force=a.force_train, backfill_venues=a.backfill_venues)