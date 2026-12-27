"""Turn the merged raw table into one typed, keyed, checked matches table."""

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


def clean(raw: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    df = select_and_rename(raw)
    df = cast_numbers(df)
    df = drop_unplayed(df)
    df = parse_dates(df)
    df = canonicalise_teams(df)
    df = add_keys_and_result(df)
    df = add_team_context(df)
    df = add_market_probs(df)

    df = df[FINAL_COLUMNS].sort_values(["match_date", "div", "home_team_id"], ignore_index=True)

    if save:
        save_matches(df)
    return df


def save_matches(df: pd.DataFrame) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.MATCHES_PATH, index=False, compression="zstd")
    print(f"cleaned -> {len(df):,} matches saved to {config.MATCHES_PATH}")
