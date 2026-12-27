"""Run the ingestion pipeline: uv run python -m footy.pipeline [step] [--force]"""

import argparse
import sys

import pandas as pd
import requests

from footy import config
from footy.clean import clean
from footy.download import download_all
from footy.merge import merge_raw
from footy.update import update
from footy.validate import validate

STEPS = ["download", "merge", "clean", "validate", "all"]


def main() -> None:
    parser = argparse.ArgumentParser(description="football-data.co.uk ingestion")
    parser.add_argument("step", nargs="?", default="all", choices=STEPS)
    parser.add_argument("--force", action="store_true", help="re-download every file")
    args = parser.parse_args()

    run_all = args.step == "all"

    if run_all and not args.force:
        try:
            matches = update()
        except requests.exceptions.ConnectionError as exc:
            parser.error(f"Unable to connect to football-data.co.uk. Check your connection. Details: {exc}")
        if validate(matches):
            sys.exit(1)
        return

    if run_all or args.step == "download":
        try:
            download_all(force_all=args.force)
        except requests.exceptions.ConnectionError as exc:
            parser.error(
                "Unable to connect to football-data.co.uk. "
                "Check your internet/DNS connection and retry. "
                f"Details: {exc}"
            )

    raw = None
    if run_all or args.step == "merge":
        raw = merge_raw()

    matches = None
    if run_all or args.step == "clean":
        if raw is None:
            raw = pd.read_parquet(config.RAW_MERGED_PATH)
        matches = clean(raw)

    if run_all or args.step == "validate":
        if matches is None:
            matches = pd.read_parquet(config.MATCHES_PATH)
        if validate(matches):
            sys.exit(1)


if __name__ == "__main__":
    main()
