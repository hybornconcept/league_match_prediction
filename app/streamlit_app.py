"""Streamlit match-prediction app: run with ``streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import difflib
import json
import re
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from matchmodel.predict import DATA, MODEL, ROOT, predict
from app.utils import (
    APP_STYLES,
    available_match_stats,
    comparison_bar_html,
    comparison_metrics_html,
    head_to_head_comparison_rows,
    head_to_head_goal_trend_rows,
    head_to_head_matches,
    head_to_head_summary,
    probability_summary_html,
)

LEAGUE_NAMES = {
    "BL": "Bundesliga",
    "EPL": "Premier League",
    "L1": "Ligue 1",
    "LL": "La Liga",
    "SA": "Serie A",
}
ESPN_LEAGUES = {
    "BL": "ger.1",
    "EPL": "eng.1",
    "L1": "fra.1",
    "LL": "esp.1",
    "SA": "ita.1",
}
TEAM_LOGO_ALIASES = {
    "ath bilbao": ("athletic club", "athletic bilbao"),
    "ath madrid": ("atletico madrid", "atletico de madrid"),
    "ein frankfurt": ("eintracht frankfurt",),
    "man city": ("manchester city",),
    "man utd": ("manchester united",),
    "nottm forest": ("nottingham forest",),
    "vallecano": ("rayo vallecano",),
    "sociedad": ("real sociedad",),
    "paris sg": ("paris saint germain", "paris saint-germain"),
}

st.set_page_config(
    page_title="Football match centre",
    page_icon=":material/sports_soccer:",
    layout="wide",
)

st.html(APP_STYLES)


@st.cache_data(ttl="1h", max_entries=2)
def history(data_mtime: float) -> pd.DataFrame:
    return pd.read_parquet(DATA)


@st.cache_data(ttl="1h", max_entries=5, show_spinner=False)
def load_team_logos(league: str) -> tuple[dict[str, str], str | None]:
    """Load public ESPN crest URLs, returning a visible error for the UI on failure."""
    try:
        response = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ESPN_LEAGUES[league]}/teams",
            timeout=(3, 8),
        )
        response.raise_for_status()
        payload = response.json()
        teams = payload["sports"][0]["leagues"][0]["teams"]
        if not isinstance(teams, list):
            raise ValueError("The club badge service returned an invalid team list.")

        logos: dict[str, str] = {}
        for item in teams:
            team = item["team"]
            logo = next(
                (
                    entry["href"]
                    for entry in team.get("logos", [])
                    if entry.get("href", "").startswith("https://")
                ),
                None,
            )
            if not logo:
                continue
            aliases = [
                team.get("displayName", ""),
                team.get("shortDisplayName", ""),
                team.get("name", ""),
            ]
            slug = team.get("slug", "")
            if "." in slug:
                aliases.append(slug.rsplit(".", 1)[-1].replace("_", " "))
            for alias in aliases:
                if alias:
                    logos.setdefault(normalize_team_name(alias), logo)
        if not logos:
            raise ValueError("The club badge service returned no crest URLs.")
        return logos, None
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def normalize_team_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    normalized = normalized.encode("ascii", "ignore").decode("ascii").casefold()
    normalized = normalized.replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", normalized).split())


def team_logo_url(team: str, logos: dict[str, str]) -> str | None:
    normalized = normalize_team_name(team)
    for alias in (team, *TEAM_LOGO_ALIASES.get(normalized, ())):
        logo = logos.get(normalize_team_name(alias))
        if logo:
            return logo
    match = difflib.get_close_matches(normalized, logos, n=1, cutoff=0.9)
    return logos[match[0]] if match else None


@st.cache_data(ttl="30m", max_entries=256)
def cached_prediction(
    home: str,
    away: str,
    fixture_date: str,
    data_mtime: float,
    model_mtime: float,
) -> dict[str, object]:
    fixture: dict[str, object] = {
        "home": home,
        "away": away,
        "date": fixture_date,
    }
    return predict([fixture], data=history(data_mtime)).iloc[0].to_dict()


def reset_team_filters() -> None:
    st.session_state.pop("home_team_filter", None)
    st.session_state.pop("away_team_filter", None)


def reset_away_if_same() -> None:
    if st.session_state.get("home_team_filter") == st.session_state.get(
        "away_team_filter"
    ):
        st.session_state.pop("away_team_filter", None)


def render_team_badge(team: str, logos: dict[str, str], width: int = 72) -> None:
    logo = team_logo_url(team, logos)
    if logo:
        st.image(logo, width=width)
    else:
        initials = "".join(part[0] for part in team.split()[:2]).upper()
        st.badge(initials or "FC", icon=":material/shield:", color="gray")


def render_previous_results(
    matches: pd.DataFrame,
    home: str,
    away: str,
    logos: dict[str, str],
) -> None:
    if matches.empty:
        st.markdown("### :material/history: Previous results")
        st.info("There are no recorded head-to-head results for this pairing yet.")
        return

    summary = head_to_head_summary(matches, home, away)
    recent = matches.head(5)
    comparison_rows = head_to_head_comparison_rows(matches, home, away)
    with st.container(border=True, key="head-to-head-card"):
        st.markdown("### :material/scoreboard: Recent results")
        result_cols = st.columns(len(recent), gap="small")
        for column, (_, match) in zip(result_cols, recent.iterrows()):
            with column.container(border=True):
                home_result, score, away_result = st.columns(
                    [1, 1.4, 1], vertical_alignment="center"
                )
                with home_result:
                    with st.container(horizontal_alignment="center"):
                        render_team_badge(match.home_team, logos, width=34)
                with score:
                    st.markdown(
                        f"**{int(match.fthg)} – {int(match.ftag)}**",
                        text_alignment="center",
                    )
                with away_result:
                    with st.container(horizontal_alignment="center"):
                        render_team_badge(match.away_team, logos, width=34)
                st.caption(
                    pd.Timestamp(match.match_date).strftime("%d %b %Y"),
                    text_alignment="center",
                )

        st.divider()
        st.markdown("#### :material/analytics: Head-to-head stats")
        st.caption(f"Team comparison across {summary['matches']} meetings.")
        _, chart_column, _ = st.columns([0.5, 3, 0.5])
        with chart_column:
            st.html(comparison_metrics_html(comparison_rows, home, away))


def render_fixture_card(
    league: str,
    season: str,
    home: str,
    away: str,
    fixture_date: date,
    logos: dict[str, str],
) -> None:
    with st.container(border=True, key="fixture-card"):
        st.markdown(
            f"#### :material/stadium: {LEAGUE_NAMES.get(league, league)}"
            f"  ·  {season}"
        )
        home_col, versus_col, away_col = st.columns(
            [1, 0.35, 1], vertical_alignment="center"
        )
        with home_col:
            with st.container(horizontal_alignment="center"):
                render_team_badge(home, logos)
                st.markdown(f"**{home}**", text_alignment="center")
                st.caption("HOME", text_alignment="center")
        with versus_col:
            st.markdown("### :material/sports_soccer:", text_alignment="center")
            st.caption("VS", text_alignment="center")
        with away_col:
            with st.container(horizontal_alignment="center"):
                render_team_badge(away, logos)
                st.markdown(f"**{away}**", text_alignment="center")
                st.caption("AWAY", text_alignment="center")
        st.caption(
            f":material/event: Match date · {fixture_date:%A, %d %B %Y}"
        )


def render_completed_match(match: pd.Series, logos: dict[str, str]) -> None:
    home = str(match.home_team)
    away = str(match.away_team)
    match_id = str(match.match_id)
    with st.container(border=True, key=f"completed-match-{match_id}"):
        st.markdown("### :material/event_available: Completed this season")
        home_col, score_col, away_col = st.columns(
            [1.2, 1, 1.2], vertical_alignment="center"
        )
        with home_col:
            with st.container(horizontal_alignment="center"):
                render_team_badge(home, logos)
                st.markdown(f"**{home}**", text_alignment="center")
        with score_col:
            st.markdown(
                f"## {int(match.fthg)} – {int(match.ftag)}",
                text_alignment="center",
            )
            st.caption("FULL TIME", text_alignment="center")
        with away_col:
            with st.container(horizontal_alignment="center"):
                render_team_badge(away, logos)
                st.markdown(f"**{away}**", text_alignment="center")
        st.caption(
            f":material/event: {pd.Timestamp(match.match_date):%A, %d %B %Y}"
            f" · {match.season}",
            text_alignment="center",
        )

        available_stats = available_match_stats(match)
        if available_stats:
            with st.container(key=f"match-stats-{match_id}"):
                st.markdown("#### :material/query_stats: Match stats")
                st.caption(
                    f"{home} on the left · {away} on the right",
                    text_alignment="center",
                )
                for label, home_key, away_key, decimals in available_stats:
                    home_value = match[home_key]
                    away_value = match[away_key]
                    home_number = 0.0 if pd.isna(home_value) else float(home_value)
                    away_number = 0.0 if pd.isna(away_value) else float(away_value)
                    scale = max(home_number, away_number)
                    home_width = 40 * home_number / scale if scale else 0
                    away_width = 40 * away_number / scale if scale else 0
                    home_display = (
                        "—"
                        if pd.isna(home_value)
                        else f"{home_number:.{decimals}f}"
                    )
                    away_display = (
                        "—"
                        if pd.isna(away_value)
                        else f"{away_number:.{decimals}f}"
                    )
                    home_col, label_col, away_col = st.columns([1, 3, 1])
                    home_col.markdown(f"**{home_display}**")
                    label_col.markdown(f"**{label}**", text_alignment="center")
                    away_col.markdown(
                        f"**{away_display}**",
                        text_alignment="right",
                    )
                    st.html(
                        comparison_bar_html(
                            label,
                            home_display,
                            away_display,
                            home_width,
                            away_width,
                        )
                    )
        else:
            st.info("Detailed match statistics are not available for this result.")


def render_prediction_cards(
    result: dict[str, object],
    home: str,
    away: str,
    meetings: pd.DataFrame,
    animation_version: int,
) -> None:
    with st.container(
        border=True, key=f"prediction-results-{animation_version}"
    ):
        probability_column, trends_column = st.columns([1, 1.15], gap="large")
        with probability_column:
            st.markdown("#### :material/bar_chart: Outcome probability")
            st.html(probability_summary_html(result, home, away))
        with trends_column.container(key="prediction-right-panel"):
            st.markdown("#### :material/trending_up: Head-to-head goal trends")
            if meetings.empty:
                st.info("No previous meetings are available for these clubs.")
            else:
                st.html(
                    comparison_metrics_html(
                        head_to_head_goal_trend_rows(meetings),
                        "Under / no",
                        "Over / yes",
                    )
                )
        st.caption(
            "Probabilities are estimates, not guarantees. Please gamble responsibly."
        )


def render_prediction_controls(
    league: str,
    season: str,
    home: str,
    away: str,
    meetings: pd.DataFrame,
    fixture_date: date,
    data_version: float,
    model_version: float,
) -> bool:
    predict_clicked = st.button(
        "Predict match",
        type="primary",
        icon=":material/query_stats:",
        width="stretch",
    )
    if predict_clicked:
        st.session_state.prediction_animation_version += 1

    prediction_signature = (
        league,
        season,
        home,
        away,
        fixture_date.isoformat(),
        data_version,
        model_version,
    )
    saved_prediction = st.session_state.get("match_prediction")
    if (
        saved_prediction is not None
        and saved_prediction["signature"] != prediction_signature
    ):
        st.session_state.pop("match_prediction")
        saved_prediction = None

    prediction_failed = False
    if predict_clicked:
        try:
            prediction = cached_prediction(
                home,
                away,
                fixture_date.isoformat(),
                data_version,
                model_version,
            )
        except ValueError as exc:
            st.error(f"Could not predict this fixture: {exc}")
            prediction_failed = True
        except FileNotFoundError as exc:
            st.error(f"The prediction model or match data could not be found: {exc}")
            prediction_failed = True
        else:
            saved_prediction = {
                "signature": prediction_signature,
                "result": prediction,
            }
            st.session_state.match_prediction = saved_prediction

    if saved_prediction is not None:
        render_prediction_cards(
            saved_prediction["result"],
            home,
            away,
            meetings,
            st.session_state.prediction_animation_version,
        )
    elif not prediction_failed:
        st.info(
            "Your prediction is ready when you are. Press **Predict match** to run it.",
            icon=":material/lock_clock:",
        )
    return predict_clicked or saved_prediction is not None


data_version = DATA.stat().st_mtime
df = history(data_version)
if df.empty:
    st.error(f"No match history is available at {DATA}.")
    st.stop()

completed = df.loc[df.ftr.isin(["H", "D", "A"]), "match_date"]
if completed.empty:
    st.error("No completed matches are available to make a prediction.")
    st.stop()
forecast_date = max(
    date.today(),
    (pd.Timestamp(completed.max()).date() + timedelta(days=7)),
)
model_version = MODEL.stat().st_mtime
st.session_state.setdefault("prediction_animation_version", 0)

st.title("TOP 5 european football leagues Match Prediction")
st.caption(
    "Explore club form, historical meetings and home-win / draw / away-win estimates."
)

league_options = sorted(df.league.unique())
filters = st.columns([1.1, 1, 1])
with filters[0]:
    league = st.selectbox(
        "League",
        league_options,
        format_func=lambda code: LEAGUE_NAMES.get(code, code),
        key="league_filter",
        on_change=reset_team_filters,
    )

league_matches = df.loc[df.league.eq(league)]
latest_season = league_matches.season.max()
latest_matches = league_matches.loc[league_matches.season.eq(latest_season)]
teams = sorted(set(latest_matches.home_team) | set(latest_matches.away_team))
if len(teams) < 2:
    st.error(f"There are not enough teams in the latest {league} season.")
    st.stop()

with filters[1]:
    home = st.selectbox(
        "Home club",
        teams,
        key="home_team_filter",
        on_change=reset_away_if_same,
    )
away_options = [team for team in teams if team != home]
if st.session_state.get("away_team_filter") not in away_options:
    st.session_state["away_team_filter"] = away_options[0]
with filters[2]:
    away = st.selectbox(
        "Away club",
        away_options,
        key="away_team_filter",
    )

logos, logo_error = load_team_logos(league)
if logo_error:
    st.warning(
        f"Club crests could not be loaded ({logo_error}); showing club initials instead.",
        icon=":material/image_not_supported:",
    )

match_tab, record_tab = st.tabs(["Match preview", "Model track record"])

with match_tab:
    meetings = head_to_head_matches(df, league, home, away)
    current_season_meetings = meetings.loc[meetings.season.eq(latest_season)]

    if current_season_meetings.empty:
        render_fixture_card(
            league, latest_season, home, away, forecast_date, logos
        )
    else:
        st.session_state.pop("match_prediction", None)
        for _, match in current_season_meetings.iterrows():
            render_completed_match(match, logos)
        played_dates = ", ".join(
            pd.to_datetime(current_season_meetings.match_date).dt.strftime(
                "%A, %d %B %Y"
            )
        )
        st.warning(
            f"This matchup has already been played this season ({played_dates}). "
            "The recorded score and match stats are shown instead of a prediction.",
            icon=":material/event_available:",
        )

    show_history = not current_season_meetings.empty
    if current_season_meetings.empty:
        show_history = render_prediction_controls(
            league,
            latest_season,
            home,
            away,
            meetings,
            forecast_date,
            data_version,
            model_version,
        )

    if show_history:
        render_previous_results(
            meetings,
            home,
            away,
            logos,
        )

with record_tab:
    st.markdown("### :material/monitoring: Out-of-sample model results")
    report_path = ROOT / "reports" / "matchmodel_evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    confidence = pd.DataFrame(report["stats"]["confidence"])
    overall = confidence.loc[confidence.min_prob.eq(0)].iloc[0]
    strong = confidence.loc[confidence.min_prob.ge(0.7)].iloc[0]
    kpis = st.columns(3)
    for column, icon, label, value in zip(
        kpis,
        (
            ":material/sports_soccer:",
            ":material/target:",
            ":material/verified:",
        ),
        (
            "Back-tested matches",
            "Overall pick hit rate",
            "Hit rate at 70%+ confidence",
        ),
        (
            f"{int(overall.picks):,}",
            f"{overall.hit_rate:.1%}",
            f"{strong.hit_rate:.1%}",
        ),
    ):
        with column.container(border=True):
            st.markdown(f"{icon} **{label}**")
            st.metric(label, value, label_visibility="collapsed")
    st.caption(
        "Stats-only model · Back-test covers matches from seasons the model had not seen."
    )
    display = confidence[
        ["min_prob", "picks", "share", "hit_rate", "stated"]
    ].rename(
        columns={
            "min_prob": "Minimum confidence",
            "picks": "Picks",
            "share": "Share of matches",
            "hit_rate": "Observed hit rate",
            "stated": "Average stated probability",
        }
    )
    st.dataframe(
        display,
        hide_index=True,
        column_config={
            "Minimum confidence": st.column_config.NumberColumn(format="percent"),
            "Picks": st.column_config.NumberColumn(format="localized"),
            "Share of matches": st.column_config.NumberColumn(format="percent"),
            "Observed hit rate": st.column_config.NumberColumn(format="percent"),
            "Average stated probability": st.column_config.NumberColumn(
                format="percent"
            ),
        },
    )

st.caption(
    "Model probabilities are estimates, not guarantees. "
    "18+ · Please gamble responsibly."
)
