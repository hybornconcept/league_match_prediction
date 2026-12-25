"""Checks that the cleaned table is complete and sane. Returns a list of problems."""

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
