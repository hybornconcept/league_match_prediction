"""Football match ingestion pipeline (football-data.co.uk, top 5 European leagues)."""


def main() -> None:
    """Entry point for `uv run footy`. Imported lazily so `python -m footy.pipeline` stays clean."""
    from footy.pipeline import main as run_pipeline

    run_pipeline()
