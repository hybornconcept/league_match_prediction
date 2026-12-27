"""Stack every raw CSV into one table, with no cleaning, so you can audit the source."""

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


def merge_files(paths: list[Path]) -> pd.DataFrame:
    """Stack just these raw files."""
    return pd.concat([read_raw_csv(p) for p in paths], ignore_index=True, sort=False).astype("string")


def merge_raw() -> pd.DataFrame:
    frames = []
    for season in config.ALL_SEASONS:
        for div in config.LEAGUES:
            path = raw_path(season, div)
            if not path.exists():
                if season == config.CURRENT_SEASON:
                    continue
                raise FileNotFoundError(f"{path} is missing. Run the download step first.")
            frames.append(read_raw_csv(path))

    merged = pd.concat(frames, ignore_index=True, sort=False).astype("string")

    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(config.RAW_MERGED_PATH, index=False)
    print(f"merged {len(frames)} files -> {len(merged):,} rows, {merged.shape[1]} columns")
    return merged
