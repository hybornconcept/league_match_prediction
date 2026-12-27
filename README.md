# league_match_prediction

Win / draw / loss probabilities for Europe's top five leagues, refreshed every day.

    football-data.co.uk (results, stats, odds) ┐
    ESPN (fixtures, venues, final scores)      ┴> clean -> validate -> retrain -> predict -> BigQuery -> Streamlit

GitHub Actions runs `python -m matchmodel.daily` at 06:17 Nigeria time. The app only reads ready-made tables,
so it opens fast and does not need torch or the model.

## 1. Run it on your computer (PowerShell, project folder)
    uv sync
    uv pip install google-cloud-bigquery db-dtypes
    uv run python -m matchmodel.daily
    uv run pytest tests
    uv run streamlit run app/streamlit_app.py

`data/processed/matches.parquet` is the history. Each run reads the latest match date in it and downloads only
the season files from a week before that date (normally 5 files). `data/raw` for past seasons is not needed.
ESPN fetching starts at the current season the first time, then a week before your latest result.

Optional, once: `uv run python -m matchmodel.daily --backfill-venues` adds venues for past seasons. It saves
them in `data/processed/espn_events.parquet`; commit that file so GitHub has them too.
**Check these lines in the output of the first run:**
- `ESPN: N of M requests failed` should not appear.
- `ESPN names not matched ...`: if a listed club is not newly promoted, create `data/team_names.json`,
  for example `{"ESPN name": "football-data name"}`, and run again.

## 2. BigQuery (once)
1. In Google Cloud, create a project, turn on billing and enable the BigQuery API. (The free sandbox expires
   tables after 60 days, which would lose your prediction log.)
2. IAM > Service accounts: create `pipeline` with roles **BigQuery Data Editor** and **BigQuery Job User**.
   Create a JSON key.
3. Create a second account `app` with **BigQuery Data Viewer** and **BigQuery Job User**, and a key.
4. Never commit either key file.

The dataset `football` and its tables are created by the first run:
`matches`, `predictions`, `oof` (back-test), `meta`, and `predictions_log` (every prediction made in the
week before kickoff, your live track record).

## 3. GitHub Actions (once)
Push the project, then in the repository: **Settings > Secrets and variables > Actions**
- Secret `GCP_SA_KEY`: the whole JSON of the `pipeline` key.
- Variable `GCP_PROJECT`: your project id.
- Variable `BQ_DATASET`: `football` (optional).

Then **Actions > daily-update > Run workflow** and check that it turns green.

## 4. Streamlit Community Cloud (once)
New app > your repository > main file `app/streamlit_app.py` > Python 3.12.
`app/requirements.txt` is used automatically. In **Advanced settings > Secrets**:

    GCP_PROJECT = "your-project-id"
    BQ_DATASET = "football"

    [gcp_service_account]
    # copy every field of the app account's JSON key as name = "value"
    type = "service_account"
    project_id = "..."
    private_key = """-----BEGIN PRIVATE KEY-----
    ...
    -----END PRIVATE KEY-----
    """
    client_email = "..."
    token_uri = "https://oauth2.googleapis.com/token"

The app caches tables for 30 minutes.

## How updating works
- Retraining happens only when results, stats, odds or model code changed. Finished seasons are cached.
- A new model is used only if it passes the quality gate; otherwise the run fails and the old data stays.
- A download or validation failure stops the run before publishing. GitHub emails you about failed runs.
- A new season starts by itself on 1 July.
- Final scores come from ESPN, so a played match stops showing a prediction at the next daily run even if
  detailed statistics have not arrived yet.

## Cautions
- The `%%writefile` cells in `notebooks/02_match_model_v2.ipynb` would **overwrite** `matchmodel/predict.py`,
  `features.py` and `models.py` with older versions. Do not rerun them.
- `setup_project.py --force` would overwrite the updated files in `src/footy/`.
- ESPN's feed is unofficial and can change. Confirm that both data sources allow commercial use before selling.

## Would notebook 01 have helped?
No meaningful gain. Log loss on unseen seasons (lower is better):

| Season | 02 model (statistics only) | 01 model | 50/50 mix |
|---|---|---|---|
| 2023-24 | 0.9738 | 0.9779 | 0.9740 |
| 2024-25 | 0.9786 | 0.9822 | 0.9789 |
| 2025-26 | 0.9869 | 0.9932 | 0.9886 |
| 2026-27 | 0.9765 | 0.9755 | 0.9744 |
