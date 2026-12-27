"""Where the app's tables live: BigQuery when GCP_PROJECT is set, always a local parquet copy too."""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("matches", "predictions", "oof", "meta")


def _client(credentials_info=None):
    from google.cloud import bigquery

    project = os.environ.get("GCP_PROJECT") or (credentials_info or {}).get("project_id")
    if credentials_info:
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_info(credentials_info)
        return bigquery.Client(project=project, credentials=creds)
    return bigquery.Client(project=project)


def dataset():
    return os.environ.get("BQ_DATASET") or "football"


def plain(df):
    """BigQuery-friendly column types."""
    df = df.copy()
    for col in df.columns:
        if "pyarrow" in str(df[col].dtype):
            df[col] = df[col].astype("float64")
    return df


def write(tables, log=None, root=ROOT, client=None):
    """Replace each table. `log` rows are appended to predictions_log, the pre-match track record."""
    folder = Path(root) / "data/serving"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    if not (client or os.environ.get("GCP_PROJECT")):
        print("GCP_PROJECT not set: saved locally only")
        return
    from google.cloud import bigquery

    client = client or _client()
    client.create_dataset(f"{client.project}.{dataset()}", exists_ok=True)
    jobs = [(n, f, "WRITE_TRUNCATE") for n, f in tables.items()]
    if log is not None and len(log):
        jobs.append(("predictions_log", log, "WRITE_APPEND"))
    for name, frame, mode in jobs:
        config = bigquery.LoadJobConfig(write_disposition=mode)
        client.load_table_from_dataframe(plain(frame), f"{client.project}.{dataset()}.{name}",
                                         job_config=config).result()
        print(f"BigQuery: {name} <- {len(frame):,} rows")


def read(name, credentials_info=None, root=ROOT):
    if name not in TABLES:
        raise ValueError(f"unknown table {name}")
    if credentials_info or os.environ.get("GCP_PROJECT"):
        client = _client(credentials_info)
        frame = client.query(f"SELECT * FROM `{client.project}.{dataset()}.{name}`").to_dataframe()
        for col in ("match_date",):
            if col in frame:
                frame[col] = pd.to_datetime(frame[col]).dt.tz_localize(None)
        return frame
    return pd.read_parquet(Path(root) / f"data/serving/{name}.parquet")
