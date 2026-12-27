"""Project-wide settings: paths, leagues, seasons and the download URL."""

from datetime import date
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

# Season codes: "2526" means 2025/26. A new season starts on 1 July, with no code change needed.
BURN_IN_SEASONS = ["2021"]  # 2020/21, behind closed doors: warm-up only
def season_code(day: date) -> str:
    start = (day.year if day.month >= 7 else day.year - 1) % 100
    return f"{start:02d}{start + 1:02d}"


CURRENT_SEASON = season_code(date.today())
MODEL_SEASONS = [f"{y:02d}{y + 1:02d}" for y in range(21, int(CURRENT_SEASON[:2]))]
ALL_SEASONS = BURN_IN_SEASONS + MODEL_SEASONS + [CURRENT_SEASON]

# The CSVs have a Time column but no time zone. This is an assumption:
# check one kickoff you know against the file before trusting kickoff_utc.
SOURCE_TZ = "Europe/London"


def season_label(season_code: str) -> str:
    """'2526' -> '2025-26'."""
    return f"20{season_code[:2]}-{season_code[2:]}"
