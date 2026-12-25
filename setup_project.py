"""Create the whole football ingestion project: folders, .gitignore and every module.

Run it from the project root, right after:

    uv init --package footy
    cd footy
    uv add pandas pyarrow requests

then:

    python setup_project.py            # skips files that already exist
    python setup_project.py --force    # overwrites everything (erases your edits)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FORCE = "--force" in sys.argv

FOLDERS = [
    "src/footy",
    "data/raw",
    "data/interim",
    "data/processed",
]

FILES = {
    "src/footy/__init__.py": r'''"""Football match ingestion pipeline (football-data.co.uk, top 5 European leagues)."""


def main() -> None:
    """Entry point for `uv run footy`. Imported lazily so `python -m footy.pipeline` stays clean."""
    from footy.pipeline import main as run_pipeline

    run_pipeline()
''',
    "src/footy/config.py": r'''"""Project-wide settings: paths, leagues, seasons and the download URL."""

from pathlib import Path

# src/footy/config.py -> parents[2] is the project root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_MERGED_PATH = INTERIM_DIR / "raw_merged.parquet"
MATCHES_PATH = PROCESSED_DIR / "matches.parquet"

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
REQUEST_DELAY_SECONDS = 1.0

# football-data.co.uk division code -> short league name
LEAGUES = {
    "E0": "EPL",
    "SP1": "LL",
    "D1": "BL",
    "I1": "SA",
    "F1": "L1",
}

# Season codes: "2526" means 2025/26.
BURN_IN_SEASONS = ["2021"]  # 2020/21, behind closed doors: warm-up only
MODEL_SEASONS = ["2122", "2223", "2324", "2425", "2526"]
CURRENT_SEASON = "2627"
ALL_SEASONS = BURN_IN_SEASONS + MODEL_SEASONS + [CURRENT_SEASON]

# The CSVs have a Time column but no time zone. This is an assumption:
# check one kickoff you know against the file before trusting kickoff_utc.
SOURCE_TZ = "Europe/London"


def season_label(season_code: str) -> str:
    """'2526' -> '2025-26'."""
    return f"20{season_code[:2]}-{season_code[2:]}"
''',
    "src/footy/download.py": r'''"""Download the raw CSV for every league and season into data/raw/<season>/<div>.csv."""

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
            fetched = download_one(season, div, force=force)
            status = "downloaded" if fetched else "cached"
            print(f"{season} {div:<3} {status}")
            if fetched:
                time.sleep(config.REQUEST_DELAY_SECONDS)
''',
    "src/footy/merge.py": r'''"""Stack every raw CSV into one table, with no cleaning, so you can audit the source."""

from pathlib import Path

import pandas as pd

from footy import config
from footy.download import raw_path


def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read one CSV as text. Some files are cp1252, others utf-8 with a BOM."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(path, dtype=str, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise last_error  # type: ignore[misc]

    df.columns = [str(col).strip() for col in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # trailing empty columns
    df = df.dropna(how="all")  # trailing empty rows

    df["season_code"] = path.parent.name
    df["div"] = path.stem
    df["source_file"] = str(path.relative_to(config.ROOT))
    return df


def merge_raw() -> pd.DataFrame:
    frames = []
    for season in config.ALL_SEASONS:
        for div in config.LEAGUES:
            path = raw_path(season, div)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing. Run the download step first.")
            frames.append(read_raw_csv(path))

    merged = pd.concat(frames, ignore_index=True, sort=False).astype("string")

    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(config.RAW_MERGED_PATH, index=False)
    print(f"merged {len(frames)} files -> {len(merged):,} rows, {merged.shape[1]} columns")
    return merged
''',
    "src/footy/clean.py": r'''"""Turn the merged raw table into one typed, keyed, checked matches table."""

import re
import unicodedata

import numpy as np
import pandas as pd

from footy import config

# Fill this when validate.py shows the same club under two names.
# "name as it appears in the CSV": "name to use everywhere"
TEAM_ALIASES: dict[str, str] = {}

# source column -> clean column
COLUMN_MAP = {
    "Date": "date",
    "Time": "time",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG": "fthg",
    "FTAG": "ftag",
    "FTR": "ftr_src",
    "HTHG": "hthg",
    "HTAG": "htag",
    "Referee": "referee",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_sot",
    "AST": "away_sot",
    "HC": "home_corners",
    "AC": "away_corners",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HY": "home_yellow",
    "AY": "away_yellow",
    "HR": "home_red",
    "AR": "away_red",
    "Avg>2.5": "odds_avg_over25",
    "Avg<2.5": "odds_avg_under25",
    "AvgC>2.5": "odds_avgc_over25",
    "AvgC<2.5": "odds_avgc_under25",
}

# bookmaker key -> source prefix. "C" after the code means closing odds.
ODDS_BOOKS = {
    "ps": "PS",  # Pinnacle, pre-closing
    "psc": "PSC",  # Pinnacle, closing
    "b365": "B365",
    "b365c": "B365C",
    "avg": "Avg",
    "avgc": "AvgC",
    "max": "Max",
    "maxc": "MaxC",
}
for _key, _prefix in ODDS_BOOKS.items():
    for _out, _suffix in (("h", "H"), ("d", "D"), ("a", "A")):
        COLUMN_MAP[f"{_prefix}{_suffix}"] = f"odds_{_key}_{_out}"

INT_COLUMNS = [
    "fthg", "ftag", "hthg", "htag",
    "home_shots", "away_shots", "home_sot", "away_sot",
    "home_corners", "away_corners", "home_fouls", "away_fouls",
    "home_yellow", "away_yellow", "home_red", "away_red",
]  # fmt: skip
ODDS_COLUMNS = [col for col in COLUMN_MAP.values() if col.startswith("odds_")]

# Closing odds only, in order of preference, for the margin-free benchmark.
MARKET_PRIORITY = ["psc", "avgc", "b365c"]

FINAL_COLUMNS = [
    "match_id", "league", "div", "season", "season_code", "is_burn_in",
    "match_date", "kickoff_utc",
    "home_team", "away_team", "home_team_id", "away_team_id",
    "fthg", "ftag", "ftr", "hthg", "htag",
    "home_shots", "away_shots", "home_sot", "away_sot",
    "home_corners", "away_corners", "home_fouls", "away_fouls",
    "home_yellow", "away_yellow", "home_red", "away_red",
    "home_games_before", "away_games_before", "home_days_rest", "away_days_rest",
    *ODDS_COLUMNS,
    "mkt_p_h", "mkt_p_d", "mkt_p_a", "mkt_source",
    "referee", "source_file",
]  # fmt: skip


def to_number(series: pd.Series, name: str) -> pd.Series:
    """Convert text to numbers and fail loudly if anything real is lost."""
    number = pd.to_numeric(series, errors="coerce")
    lost = series.notna() & number.isna()
    if lost.any():
        examples = series[lost].unique()[:5]
        raise ValueError(f"{name}: {int(lost.sum())} unparseable values, e.g. {examples}")
    return number


def slugify(name: str) -> str:
    """'Nott'm Forest' -> 'nott_m_forest'. Strips accents and punctuation."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def select_and_rename(raw: pd.DataFrame) -> pd.DataFrame:
    keep = list(COLUMN_MAP) + ["season_code", "div", "source_file"]
    # reindex adds any column a season is missing as all-empty instead of failing
    return raw.reindex(columns=keep).rename(columns=COLUMN_MAP)


def cast_numbers(df: pd.DataFrame) -> pd.DataFrame:
    for col in INT_COLUMNS:
        df[col] = to_number(df[col], col).astype("Int64")
    for col in ODDS_COLUMNS:
        df[col] = to_number(df[col], col).astype("float64")
    return df


def drop_unplayed(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with no teams, date or full-time score."""
    bad = df[["date", "home_team", "away_team", "fthg", "ftag"]].isna().any(axis=1)
    if bad.any():
        print(f"dropping {int(bad.sum())} rows with no date, team or score")
    return df.loc[~bad].copy()


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Dates arrive as dd/mm/yy or dd/mm/yyyy, sometimes mixed in one file."""
    df["match_date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=True)

    clock = df["match_date"].dt.strftime("%Y-%m-%d") + " " + df["time"].str.strip()
    local = pd.to_datetime(clock, format="%Y-%m-%d %H:%M", errors="coerce")
    local = local.dt.tz_localize(config.SOURCE_TZ, ambiguous="NaT", nonexistent="NaT")
    df["kickoff_utc"] = local.dt.tz_convert("UTC")
    return df


def canonicalise_teams(df: pd.DataFrame) -> pd.DataFrame:
    for side in ("home", "away"):
        col = f"{side}_team"
        tidy = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
        df[col] = tidy.map(lambda name: TEAM_ALIASES.get(name, name))
        df[f"{col}_id"] = df[col].map(slugify)
    return df


def add_keys_and_result(df: pd.DataFrame) -> pd.DataFrame:
    df["league"] = df["div"].map(config.LEAGUES)
    df["season"] = df["season_code"].map(config.season_label)
    df["is_burn_in"] = df["season_code"].isin(config.BURN_IN_SEASONS)
    df["match_id"] = (
        df["season"] + "_" + df["div"] + "_" + df["home_team_id"] + "_" + df["away_team_id"]
    )

    # Derive the result from the goals, then check it against the file's own FTR.
    home_goals = df["fthg"].to_numpy("int64")
    away_goals = df["ftag"].to_numpy("int64")
    df["ftr"] = np.select([home_goals > away_goals, home_goals == away_goals], ["H", "D"], "A")
    mismatch = df["ftr_src"].notna() & (df["ftr_src"] != df["ftr"])
    if mismatch.any():
        raise ValueError(f"FTR disagrees with the score in {int(mismatch.sum())} rows:\n"
                         f"{df.loc[mismatch, ['match_id', 'fthg', 'ftag', 'ftr_src']]}")  # fmt: skip

    duplicated = df["match_id"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(f"duplicate match_id:\n{df.loc[duplicated, ['match_id', 'match_date']]}")
    return df


def add_team_context(df: pd.DataFrame) -> pd.DataFrame:
    """Matches already played and days since the previous league match, per team per season."""
    base = df[["match_id", "div", "season_code", "match_date"]]
    long = pd.concat(
        [
            base.assign(side="home", team_id=df["home_team_id"]),
            base.assign(side="away", team_id=df["away_team_id"]),
        ],
        ignore_index=True,
    ).sort_values(["div", "season_code", "team_id", "match_date", "match_id"])

    group = long.groupby(["div", "season_code", "team_id"])
    long["games_before"] = group.cumcount()
    long["days_rest"] = (long["match_date"] - group["match_date"].shift()).dt.days

    wide = long.pivot(index="match_id", columns="side", values=["games_before", "days_rest"])
    for metric in ("games_before", "days_rest"):
        for side in ("home", "away"):
            df[f"{side}_{metric}"] = df["match_id"].map(wide[(metric, side)])
    df["home_games_before"] = df["home_games_before"].astype("Int64")
    df["away_games_before"] = df["away_games_before"].astype("Int64")
    return df


def add_market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Margin-free probabilities from closing odds: p = (1/odds) / sum(1/odds)."""
    probs = pd.DataFrame(np.nan, index=df.index, columns=["mkt_p_h", "mkt_p_d", "mkt_p_a"])
    source = pd.Series(pd.NA, index=df.index, dtype="string")

    for book in MARKET_PRIORITY:
        h, d, a = (df[f"odds_{book}_{outcome}"] for outcome in "hda")
        usable = (h > 1) & (d > 1) & (a > 1) & probs["mkt_p_h"].isna()
        if not usable.any():
            continue
        inverse = pd.concat([1 / h, 1 / d, 1 / a], axis=1)
        normalised = inverse.div(inverse.sum(axis=1), axis=0)
        probs.loc[usable, :] = normalised.loc[usable].to_numpy()
        source[usable] = book

    df[["mkt_p_h", "mkt_p_d", "mkt_p_a"]] = probs
    df["mkt_source"] = source
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = select_and_rename(raw)
    df = cast_numbers(df)
    df = drop_unplayed(df)
    df = parse_dates(df)
    df = canonicalise_teams(df)
    df = add_keys_and_result(df)
    df = add_team_context(df)
    df = add_market_probs(df)

    df = df[FINAL_COLUMNS].sort_values(["match_date", "div", "home_team_id"], ignore_index=True)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.MATCHES_PATH, index=False, compression="zstd")
    print(f"cleaned -> {len(df):,} matches saved to {config.MATCHES_PATH}")
    return df
''',
    "src/footy/validate.py": r'''"""Checks that the cleaned table is complete and sane. Returns a list of problems."""

import pandas as pd

from footy import config

COVERAGE_COLUMNS = ["kickoff_utc", "home_shots", "home_sot", "odds_psc_h", "odds_avgc_h", "mkt_p_h"]


def expected_teams(div: str, season_code: str) -> int:
    """Bundesliga has 18 clubs. Ligue 1 went from 20 to 18 in 2023/24."""
    if div == "D1":
        return 18
    if div == "F1" and season_code >= "2324":
        return 18
    return 20


def validate(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []

    # 1. Complete seasons must have every match and every club.
    counts = df.groupby(["season_code", "div"]).agg(
        matches=("match_id", "size"),
        teams=("home_team_id", "nunique"),
    )
    for (season, div), row in counts.iterrows():
        teams = expected_teams(div, season)
        full = teams * (teams - 1)
        if season == config.CURRENT_SEASON:
            if row["teams"] > teams or row["matches"] > full:
                problems.append(f"{season} {div}: too many teams or matches ({dict(row)})")
        elif row["matches"] != full or row["teams"] != teams:
            problems.append(
                f"{season} {div}: {row['matches']} matches / {row['teams']} teams, "
                f"expected {full} / {teams}"
            )

    # 2. Dates must sit inside the season window.
    start = pd.to_datetime("20" + df["season_code"].str[:2] + "-07-01")
    end = pd.to_datetime("20" + df["season_code"].str[2:] + "-07-31")
    outside = (df["match_date"] < start) | (df["match_date"] > end)
    if outside.any():
        problems.append(f"{int(outside.sum())} matches dated outside their season window")

    # 3. Value ranges.
    goal_cols = ["fthg", "ftag"]
    if (df[goal_cols] < 0).any().any():
        problems.append("negative goals found")
    odds_cols = [c for c in df.columns if c.startswith("odds_") and "over" not in c and "under" not in c]
    for col in odds_cols:
        if (df[col].dropna() <= 1).any():
            problems.append(f"{col} has odds at or below 1.0")

    # 4. Coverage report: share of non-empty values per season.
    coverage = df.groupby("season_code")[COVERAGE_COLUMNS].agg(lambda s: s.notna().mean()).round(2)
    print("\nColumn coverage by season (1.00 = fully populated):")
    print(coverage.to_string())

    # 5. Clubs seen in only one season: either promoted/relegated, or a name variant.
    seasons_per_club = df.groupby(["div", "home_team"])["season_code"].nunique()
    rare = seasons_per_club[seasons_per_club == 1]
    print(f"\nClubs seen in only one season ({len(rare)}). Scan for name variants:")
    print(rare.reset_index()[["div", "home_team"]].to_string(index=False))

    print("\nProblems:" if problems else "\nNo structural problems found.")
    for problem in problems:
        print(f"  - {problem}")
    return problems
''',
    "src/footy/pipeline.py": r'''"""Run the ingestion pipeline: uv run python -m footy.pipeline [step] [--force]"""

import argparse
import sys

import pandas as pd

from footy import config
from footy.clean import clean
from footy.download import download_all
from footy.merge import merge_raw
from footy.validate import validate

STEPS = ["download", "merge", "clean", "validate", "all"]


def main() -> None:
    parser = argparse.ArgumentParser(description="football-data.co.uk ingestion")
    parser.add_argument("step", nargs="?", default="all", choices=STEPS)
    parser.add_argument("--force", action="store_true", help="re-download every file")
    args = parser.parse_args()

    run_all = args.step == "all"

    if run_all or args.step == "download":
        download_all(force_all=args.force)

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
''',
    ".gitignore": r'''# data is rebuilt by the pipeline; football-data.co.uk claims copyright on its CSVs
data/
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
''',
}


def should_write(path: Path, relative: str) -> bool:
    if not path.exists() or FORCE:
        return True
    # uv init --package leaves a stub __init__.py that we replace.
    if relative.endswith("__init__.py") and "Hello from" in path.read_text():
        return True
    return False


def write_gitignore(text: str) -> None:
    """uv init already creates a .gitignore, so add our lines instead of replacing it."""
    path = ROOT / ".gitignore"
    existing = path.read_text() if path.exists() else ""
    if "data/" in existing.splitlines():
        print("kept     .gitignore (already ignores data/)")
        return
    path.write_text(existing.rstrip("\n") + "\n\n" + text if existing else text)
    print("written  .gitignore (added data/ rules)")


def main() -> None:
    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
        print(f"folder   {folder}")

    for relative, text in FILES.items():
        if relative == ".gitignore":
            write_gitignore(text)
            continue
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if should_write(path, relative):
            path.write_text(text, encoding="utf-8")
            print(f"written  {relative}")
        else:
            print(f"kept     {relative} (already exists, use --force to overwrite)")

    print("\nDone. Next: uv run footy")


if __name__ == "__main__":
    main()