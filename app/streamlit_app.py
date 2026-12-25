"""Streamlit match-prediction app: run with ``streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import (
    APP_STYLES,
    DATA_PATH,
    LEAGUE_NAMES,
    MODEL_PATH,
    REPORT_PATH,
    available_match_stats,
    comparison_metrics_html,
    evaluation_summary,
    fetch_team_logos,
    file_mtime,
    forecast_window_date,
    head_to_head_comparison_rows,
    head_to_head_goal_trend_rows,
    head_to_head_matches,
    league_snapshot,
    load_match_history,
    match_stats_html,
    probability_summary_html,
    run_prediction,
    team_initials,
    team_logo_url,
)

st.set_page_config(
    page_title="Football match centre",
    page_icon=":material/sports_soccer:",
    layout="wide",
)
st.html(APP_STYLES)


@st.cache_data(ttl="1h", max_entries=2)
def history(data_mtime: float) -> pd.DataFrame:
    return load_match_history()


@st.cache_data(ttl="1h", max_entries=5, show_spinner=False)
def load_team_logos(league: str) -> tuple[dict[str, str], str | None]:
    return fetch_team_logos(league)


@st.cache_data(ttl="30m", max_entries=256)
def cached_prediction(
    home: str,
    away: str,
    fixture_date: str,
    data_mtime: float,
    model_mtime: float,
) -> dict[str, object]:
    return run_prediction(home, away, fixture_date, history(data_mtime))


@st.cache_data(ttl="1h", max_entries=2)
def load_evaluation_data(report_mtime: float) -> tuple[list[tuple[str, str, str]], pd.DataFrame]:
    return evaluation_summary()


def reset_team_filters() -> None:
    for key in ("home_team_filter", "away_team_filter"):
        st.session_state.pop(key, None)


def reset_away_if_same() -> None:
    if st.session_state.get("home_team_filter") == st.session_state.get("away_team_filter"):
        st.session_state.pop("away_team_filter", None)


def render_team_badge(team: str, logos: dict[str, str], width: int = 72) -> None:
    if logo := team_logo_url(team, logos):
        st.image(logo, width=width)
    else:
        st.badge(team_initials(team), icon=":material/shield:", color="gray")


def render_matchup_header(
    home: str,
    away: str,
    logos: dict[str, str],
    center_title: str,
    center_caption: str,
    *,
    show_roles: bool = False,
    ratios: tuple[float, float, float] = (1.0, 0.35, 1.0),
) -> None:
    home_col, center_col, away_col = st.columns(list(ratios), vertical_alignment="center")
    for column, team, role in ((home_col, home, "HOME"), (away_col, away, "AWAY")):
        with column, st.container(horizontal_alignment="center"):
            render_team_badge(team, logos)
            st.markdown(f"**{team}**", text_alignment="center")
            if show_roles:
                st.caption(role, text_alignment="center")
    with center_col:
        st.markdown(center_title, text_alignment="center")
        st.caption(center_caption, text_alignment="center")


def render_previous_results(
    matches: pd.DataFrame, home: str, away: str, logos: dict[str, str]
) -> None:
    if matches.empty:
        st.markdown("### :material/history: Previous results")
        st.info("There are no recorded head-to-head results for this pairing yet.")
        return

    recent = matches.head(5)
    with st.container(border=True, key="head-to-head-card"):
        st.markdown("### :material/scoreboard: Recent results")
        for column, (_, match) in zip(st.columns(len(recent), gap="small"), recent.iterrows()):
            with column.container(border=True):
                h_col, score_col, a_col = st.columns([1, 1.4, 1], vertical_alignment="center")
                for team_col, team in ((h_col, match.home_team), (a_col, match.away_team)):
                    with team_col, st.container(horizontal_alignment="center"):
                        render_team_badge(team, logos, width=34)
                score_col.markdown(
                    f"**{int(match.fthg)} – {int(match.ftag)}**", text_alignment="center"
                )
                st.caption(
                    pd.Timestamp(match.match_date).strftime("%d %b %Y"), text_alignment="center"
                )

        st.divider()
        st.markdown("#### :material/analytics: Head-to-head stats")
        st.caption(f"Team comparison across {len(matches)} meetings.")
        _, chart_column, _ = st.columns([0.5, 3, 0.5])
        chart_column.html(
            comparison_metrics_html(head_to_head_comparison_rows(matches, home, away), home, away)
        )


def render_fixture_card(
    league: str,
    season: str,
    home: str,
    away: str,
    fixture_date: date,
    logos: dict[str, str],
) -> None:
    with st.container(border=True, key="fixture-card"):
        st.markdown(f"#### :material/stadium: {LEAGUE_NAMES.get(league, league)}  ·  {season}")
        render_matchup_header(
            home, away, logos, "### :material/sports_soccer:", "VS", show_roles=True
        )
        st.caption(f":material/event: Match date · {fixture_date:%A, %d %B %Y}")


def render_completed_match(match: pd.Series, logos: dict[str, str]) -> None:
    home, away, match_id = str(match.home_team), str(match.away_team), str(match.match_id)
    with st.container(border=True, key=f"completed-match-{match_id}"):
        st.markdown("### :material/event_available: Completed this season")
        render_matchup_header(
            home,
            away,
            logos,
            f"## {int(match.fthg)} – {int(match.ftag)}",
            "FULL TIME",
            ratios=(1.2, 1.0, 1.2),
        )
        st.caption(
            f":material/event: {pd.Timestamp(match.match_date):%A, %d %B %Y} · {match.season}",
            text_alignment="center",
        )
        if stats := available_match_stats(match):
            with st.container(key=f"match-stats-{match_id}"):
                st.markdown("#### :material/query_stats: Match stats")
                st.caption(f"{home} on the left · {away} on the right", text_alignment="center")
                st.html(match_stats_html(match, stats))
        else:
            st.info("Detailed match statistics are not available for this result.")


def render_prediction_cards(
    result: dict[str, object],
    home: str,
    away: str,
    meetings: pd.DataFrame,
    animation_version: int,
) -> None:
    with st.container(border=True, key=f"prediction-results-{animation_version}"):
        prob_col, trends_col = st.columns([1, 1.15], gap="large")
        with prob_col:
            st.markdown("#### :material/bar_chart: Outcome probability")
            st.html(probability_summary_html(result, home, away))
        with trends_col.container(key="prediction-right-panel"):
            st.markdown("#### :material/trending_up: Head-to-head goal trends")
            if meetings.empty:
                st.info("No previous meetings are available for these clubs.")
            else:
                st.html(
                    comparison_metrics_html(
                        head_to_head_goal_trend_rows(meetings), "Under / no", "Over / yes"
                    )
                )
        st.caption("Probabilities are estimates, not guarantees. Please gamble responsibly.")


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
        "Predict match", type="primary", icon=":material/query_stats:", width="stretch"
    )
    if predict_clicked:
        st.session_state.prediction_animation_version += 1

    signature = (league, season, home, away, fixture_date.isoformat(), data_version, model_version)
    saved = st.session_state.get("match_prediction")
    if saved is not None and saved["signature"] != signature:
        st.session_state.pop("match_prediction")
        saved = None

    prediction_failed = False
    if predict_clicked:
        try:
            result = cached_prediction(
                home, away, fixture_date.isoformat(), data_version, model_version
            )
        except (ValueError, FileNotFoundError) as exc:
            prefix = (
                "Could not predict this fixture"
                if isinstance(exc, ValueError)
                else "The prediction model or match data could not be found"
            )
            st.error(f"{prefix}: {exc}")
            prediction_failed = True
        else:
            saved = {"signature": signature, "result": result}
            st.session_state.match_prediction = saved

    if saved is not None:
        render_prediction_cards(
            saved["result"], home, away, meetings, st.session_state.prediction_animation_version
        )
    elif not prediction_failed:
        st.info(
            "Your prediction is ready when you are. Press **Predict match** to run it.",
            icon=":material/lock_clock:",
        )
    return predict_clicked or saved is not None


if not DATA_PATH.exists():
    st.error(f"No match history is available at {DATA_PATH}.")
    st.stop()

data_version = DATA_PATH.stat().st_mtime
df = history(data_version)
if df.empty or (forecast_date := forecast_window_date(df)) is None:
    st.error(
        f"No match history is available at {DATA_PATH}."
        if df.empty
        else "No completed matches are available to make a prediction."
    )
    st.stop()

model_version = file_mtime(MODEL_PATH)
st.session_state.setdefault("prediction_animation_version", 0)

st.title("TOP 5 european football leagues Match Prediction")
st.caption("Explore club form, historical meetings and home-win / draw / away-win estimates.")

filters = st.columns([1.1, 1, 1])
league = filters[0].selectbox(
    "League",
    sorted(df.league.unique()),
    format_func=lambda code: LEAGUE_NAMES.get(code, code),
    key="league_filter",
    on_change=reset_team_filters,
)

latest_season, teams = league_snapshot(df, league)
if len(teams) < 2:
    st.error(f"There are not enough teams in the latest {league} season.")
    st.stop()

home = filters[1].selectbox(
    "Home club", teams, key="home_team_filter", on_change=reset_away_if_same
)
away_options = [team for team in teams if team != home]
if st.session_state.get("away_team_filter") not in away_options:
    st.session_state["away_team_filter"] = away_options[0]
away = filters[2].selectbox("Away club", away_options, key="away_team_filter")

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
        render_fixture_card(league, latest_season, home, away, forecast_date, logos)
        show_history = render_prediction_controls(
            league, latest_season, home, away, meetings, forecast_date, data_version, model_version
        )
    else:
        st.session_state.pop("match_prediction", None)
        played_dates = ", ".join(
            pd.to_datetime(current_season_meetings.match_date).dt.strftime("%A, %d %B %Y")
        )
        st.warning(
            f"This matchup has already been played this season ({played_dates}). "
            "The recorded score and match stats are shown instead of a prediction.",
            icon=":material/event_available:",
        )
        for _, match in current_season_meetings.iterrows():
            render_completed_match(match, logos)
        show_history = True

    if show_history:
        render_previous_results(meetings, home, away, logos)

with record_tab:
    st.markdown("### :material/monitoring: Out-of-sample model results")
    if not REPORT_PATH.exists():
        st.info("No evaluation report is available yet.")
    else:
        kpis, display = load_evaluation_data(REPORT_PATH.stat().st_mtime)
        for column, (icon, label, value) in zip(st.columns(len(kpis)), kpis):
            with column.container(border=True):
                st.markdown(f"{icon} **{label}**")
                st.metric(label, value, label_visibility="collapsed")
        st.caption("Stats-only model · Back-test covers matches from seasons the model had not seen.")
        st.dataframe(
            display,
            hide_index=True,
            column_config={
                col: st.column_config.NumberColumn(
                    format="localized" if col == "Picks" else "percent"
                )
                for col in display.columns
            },
        )

st.caption("Model probabilities are estimates, not guarantees. 18+ · Please gamble responsibly.")
