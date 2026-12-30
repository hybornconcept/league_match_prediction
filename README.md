# ⚽ Top 5 European Leagues: Match Prediction

**Calibrated win / draw / loss probabilities for the Premier League, La Liga, Bundesliga, Serie A and Ligue 1, rebuilt every day and tested only on matches the model had never seen.**

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU-EE4C2C?logo=pytorch&logoColor=white)
![BigQuery](https://img.shields.io/badge/Warehouse-BigQuery-4285F4?logo=googlebigquery&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![daily-update](https://github.com/hybornconcept/league_match_prediction/actions/workflows/daily.yml/badge.svg)](https://github.com/hybornconcept/league_match_prediction/actions/workflows/daily.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<!-- After deploying, delete this comment and add: **[▶ Open the live dashboard](https://your-app.streamlit.app)** -->

![Pipeline flowchart: data sources, ingestion, models, BigQuery and the Streamlit app](images/pipeline_flowchart.png)

[Results](#results) · [The app](#the-app) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Deploy](#deploy) · [Limitations](#limitations)

## Why this project

Plenty of football predictors advertise high accuracy. Few show how it was measured. This one is built so every number can be checked:

- **No peeking.** Each match is described using only what was known before that date.
- **Walk-forward testing.** A season is scored by models trained on earlier seasons alone.
- **A quality gate.** A new model that fails the test never replaces the old one.
- **A public track record.** Picks made before kickoff are logged and shown next to what happened, misses included.

## Results

Back-test on **6,000 unseen matches**, 2023-24 to December 2026.

| | Accuracy | Log loss (lower is better) |
| --- | ---: | ---: |
| Always pick the home side | 43.3% | n/a |
| Model, statistics only | 53.3% | 0.979 |
| **Model, with pre-match odds** | **53.8%** | **0.968** |
| Average bookmaker odds | 54.0% | 0.966 |

Football has a lot of luck in it. The model comes close to the bookmakers but **does not beat them**, and this project does not claim to.

**Confidence means something.** When the model is surer, it is right more often (statistics only):

| Model's top probability | Share of matches | Correct |
| --- | ---: | ---: |
| Any | 100% | 53.3% |
| 60% or more | 25% | 70.9% |
| 70% or more | 10% | 78.5% |
| 80% or more | 2% | 88.8% |

**Goals markets** (7,826 unseen matches):

| Market | Model | League's usual rate |
| --- | ---: | ---: |
| Over 2.5 goals | 57.1% | 54.2% |
| Both teams to score | 55.1% | 54.4% |

The edge on "both teams to score" is very small.

## The app

| Tab | What you get |
| --- | --- |
| **Match preview** | Pick two clubs and see win, draw and loss probabilities, recent form and past meetings |
| **Goals markets** | Over 2.5 goals and both teams to score |
| **Season track record** | This season's played matches: the pick, the result, hit or miss |
| **AI chat** | Questions in plain English about fixtures, form, tables and accuracy |
| **Model track record** | Sliders for confidence and temperature over the back-test |

The chat model never makes predictions. It can only read the app's tables through a fixed set of tools, and every percentage it quotes is checked against them before you see it.

## How it works

1. **Collect.** Results, match statistics and odds come from [football-data.co.uk](https://www.football-data.co.uk/); fixtures, venues and final scores from ESPN. Only recent data is downloaded on each run.
2. **Validate.** Bad data stops the run, and yesterday's good data stays live.
3. **Engineer features.** Elo, pi-ratings, attack and defence strength, rest days, rolling form and each side's last 10 matches.
4. **Blend four models.**

   | Model | What it adds |
   | --- | --- |
   | Logistic regression | A stable baseline |
   | LightGBM | Non-linear interactions |
   | Poisson with Dixon-Coles correction | Goals and scorelines |
   | GRU neural network (PyTorch) | Patterns across recent match sequences |

   The blend weights and temperature are learned from earlier seasons only.
5. **Publish.** Tables go to BigQuery, with a local Parquet copy. The app reads finished tables, so it needs no PyTorch and no model file.
6. **Repeat.** GitHub Actions runs the whole chain at 06:17 Nigeria time every day.

## Quick start

You need Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hybornconcept/league_match_prediction.git
cd league_match_prediction
uv sync
uv run python -m matchmodel.daily          # fetch, train, predict
uv run python -m pytest -q                 # tests
uv run streamlit run app/streamlit_app.py  # open the app
```

No cloud account is needed: without `GCP_PROJECT`, tables are saved in `data/serving/`.

To switch on BigQuery and the chat, create a `.env` file (never commit it) and add `--env-file .env` after `uv run`:

```ini
GCP_PROJECT=your-project-id
BQ_DATASET=your_dataset
GOOGLE_APPLICATION_CREDENTIALS=credentials.json
GROQ_API_KEY=your-groq-key
```

Predict a single match from the command line:

```bash
uv run python -m matchmodel.predict --home Barcelona --away "Real Madrid" --date 2027-01-10
```

## Deploy

<details>
<summary><b>BigQuery, GitHub Actions and Streamlit Community Cloud</b></summary>

**BigQuery**

1. Create a project and enable the BigQuery API. Turn on billing: the free sandbox expires tables after 60 days, which would erase the prediction log.
2. Create a service account for the pipeline with **BigQuery Data Editor** and **BigQuery Job User**.
3. Create a second one for the app with **BigQuery Data Viewer** and **BigQuery Job User**.

**GitHub Actions** (Settings → Secrets and variables → Actions)

| Name | Type | Value |
| --- | --- | --- |
| `GCP_SA_KEY` | Secret | The pipeline account's JSON key |
| `GCP_PROJECT` | Variable | Your project ID |
| `BQ_DATASET` | Variable | Your dataset name |

Then run **Actions → daily-update → Run workflow**.

**Streamlit Community Cloud**

Set the main file to `app/streamlit_app.py` and Python to 3.12. Dependencies come from `app/requirements.txt`. Add these under **Secrets**, keeping the first three lines above the section header:

```toml
GROQ_API_KEY = "your-groq-key"
GCP_PROJECT = "your-project-id"
BQ_DATASET = "your_dataset"

[gcp_service_account]
# every field from the app account's JSON key, as name = "value"
```

</details>

## Project map

```text
app/            Streamlit app (one file per tab in app/tabs/)
matchmodel/     features, models, training, prediction, daily job
src/footy/      download, clean, merge and validate
tests/          model, pipeline and app tests
notebooks/      research notebooks
reports/        evaluation results
.github/        daily workflow
```

> The notebooks are kept as research history. Do not rerun the `%%writefile` cells in `02_match_model_v2.ipynb`: they would overwrite newer code in `matchmodel/`.

## Limitations

- Predictions are probabilities, not certainties. Draws are especially hard to call.
- The model covers league matches in these five leagues only. It does not know about injuries, suspensions or line-ups.
- Fixtures far in the future use today's form and will change as results come in.
- ESPN's feed is unofficial and can change without notice. Check the data providers' terms before any commercial use.

**18+ · For information only, not betting advice. Please gamble responsibly.**

## Author

Built by **Franklyn** ([@hybornconcept](https://github.com/hybornconcept)) · HYBORN

Released under the [MIT License](LICENSE).
