"""Run with:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import os
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

from matchmodel import metrics, store  # noqa: E402
from utils import (APP_STYLES, LEAGUE_NAMES, available_match_stats, comparison_metrics_html,  # noqa: E402
                   fetch_team_logos, head_to_head_comparison_rows, head_to_head_goal_trend_rows,
                   head_to_head_matches, league_snapshot, match_stats_html, probability_summary_html, team_initials, team_logo_url)

st.set_page_config(page_title="Football match centre", page_icon=":material/sports_soccer:", layout="wide")
st.html(APP_STYLES)

try:
    SECRETS = dict(st.secrets["gcp_service_account"]) if "gcp_service_account" in st.secrets else None
    for key in ("GCP_PROJECT", "BQ_DATASET"):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]
except FileNotFoundError:
    SECRETS = None


@st.cache_data(ttl="30m", show_spinner="Loading match data...")
def table(name: str) -> pd.DataFrame:
    return store.read(name, SECRETS)


@st.cache_data(ttl="24h", show_spinner=False)
def cached_logos(league: str) -> dict[str, str]:
    logos, error = fetch_team_logos(league)
    if error:  # raising keeps a failed download out of the cache
        raise RuntimeError(error)
    return logos


def load_team_logos(league: str) -> tuple[dict[str, str], str | None]:
    try:
        return cached_logos(league), None
    except RuntimeError as error:
        return {}, str(error)


def reset_team_filters() -> None:
    for key in ("home_team_filter", "away_team_filter"):
        st.session_state.pop(key, None)


def reset_away_if_same() -> None:
    if st.session_state.get("home_team_filter") == st.session_state.get("away_team_filter"):
        st.session_state.pop("away_team_filter", None)


def when(row) -> str:
    """'Saturday, 02 January 2027 · 16:00 WAT · Anfield' (time in Nigeria)."""
    parts = [f"{pd.Timestamp(row.match_date):%A, %d %B %Y}"]
    if pd.notna(row.kickoff_utc):
        parts.append(f"{pd.Timestamp(row.kickoff_utc).tz_convert('Africa/Lagos'):%H:%M} WAT")
    parts.append(row.venue if pd.notna(row.venue) else "Venue not available")
    return " · ".join(parts)


def render_team_badge(team: str, logos: dict[str, str], width: int = 72) -> None:
    if logo := team_logo_url(team, logos):
        st.image(logo, width=width)
    else:
        st.badge(team_initials(team), icon=":material/shield:", color="gray")


def render_matchup_header(home, away, logos, center_title, center_caption, *,
                          show_roles=False, ratios=(1.0, 0.35, 1.0)) -> None:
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


def render_previous_results(meetings: pd.DataFrame, home: str, away: str, logos: dict) -> None:
    if meetings.empty:
        st.markdown("### :material/history: Previous results")
        st.info("There are no recorded head-to-head results for this pairing yet.")
        return
    recent = meetings.head(5)
    with st.container(border=True, key="head-to-head-card"):
        st.markdown("### :material/scoreboard: Recent results")
        for column, (_, match) in zip(st.columns(len(recent), gap="small"), recent.iterrows()):
            with column.container(border=True):
                h_col, score_col, a_col = st.columns([1, 1.4, 1], vertical_alignment="center")
                for team_col, team in ((h_col, match.home_team), (a_col, match.away_team)):
                    with team_col, st.container(horizontal_alignment="center"):
                        render_team_badge(team, logos, width=34)
                score_col.markdown(f"**{int(match.fthg)} – {int(match.ftag)}**", text_alignment="center")
                st.caption(f"{pd.Timestamp(match.match_date):%d %b %Y}", text_alignment="center")
                # if pd.notna(match.venue):
                #     st.caption(match.venue, text_alignment="center")
        st.divider()
        st.markdown("#### :material/analytics: Head-to-head stats")
        st.caption(f"Team comparison across {len(meetings)} meetings.")
        _, chart_column, _ = st.columns([0.5, 3, 0.5])
        chart_column.html(comparison_metrics_html(
            head_to_head_comparison_rows(meetings, home, away), home, away))


def render_fixture_card(league: str, season: str, fixture: pd.Series, logos: dict) -> None:
    with st.container(border=True, key="fixture-card"):
        st.markdown(f"#### :material/stadium: {LEAGUE_NAMES.get(league, league)}  ·  {season}")
        render_matchup_header(fixture.home, fixture.away, logos,
                              "### :material/sports_soccer:", "VS", show_roles=True)
        st.caption(f":material/event: Match date · {when(fixture)}" if fixture.scheduled else
                   ":material/event: Date not announced yet (estimate from current form)")


def render_completed_match(match: pd.Series, logos: dict) -> None:
    home, away, match_id = str(match.home_team), str(match.away_team), str(match.match_id)
    with st.container(border=True, key=f"completed-match-{match_id}"):
        st.markdown("### :material/event_available: Completed this season")
        render_matchup_header(home, away, logos, f"## {int(match.fthg)} – {int(match.ftag)}",
                              "FULL TIME", ratios=(1.2, 1.0, 1.2))
        st.caption(f":material/event: {when(match)} · {match.season}", text_alignment="center")
        stats = [] if match.stats_pending else available_match_stats(match)
        if stats:
            with st.container(key=f"match-stats-{match_id}"):
                st.markdown("#### :material/query_stats: Match stats")
                st.caption(f"{home} on the left · {away} on the right", text_alignment="center")
                st.html(match_stats_html(match, stats))
        else:
            st.info("Detailed match statistics are not available for this result yet.")


def render_prediction_cards(result: dict, home: str, away: str, meetings: pd.DataFrame,
                            animation_version: int) -> None:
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
                st.html(comparison_metrics_html(
                    head_to_head_goal_trend_rows(meetings), "Under / no", "Over / yes"))
        st.caption("Probabilities are estimates, not guarantees. Please gamble responsibly.")


def render_prediction_controls(fixture: pd.Series, meetings: pd.DataFrame, signature: tuple) -> bool:
    """The button reveals the prediction made by the daily run. Returns True once it is shown."""
    if st.button("Predict match", type="primary", icon=":material/query_stats:", width="stretch"):
        st.session_state.prediction_animation_version += 1
        st.session_state.match_prediction = signature
    if st.session_state.get("match_prediction") != signature:
        st.session_state.pop("match_prediction", None)
        st.info("Your prediction is ready when you are. Press **Predict match** to run it.",
                icon=":material/lock_clock:")
        return False
    result = {"home_win_%": fixture.home_win_pct, "draw_%": fixture.draw_pct,
              "away_win_%": fixture.away_win_pct, "double_chance_%": fixture.double_chance_pct,
              "double_chance": fixture.double_chance, "pick": fixture.pick,
              "confidence": fixture.confidence, "model": fixture.model}
    render_prediction_cards(result, fixture.home, fixture.away, meetings,
                            st.session_state.prediction_animation_version)
    return True


def record_tab(oof: pd.DataFrame) -> None:
    st.caption("How the model did on past matches it had NOT seen. The sliders explore those results; "
               "they do not change the live predictions.")
    with st.expander("What do these words mean?", expanded=False):
        st.markdown(
            "- **Accuracy**: out of the matches kept, how often the pick was right.\n"
            "- **Precision**: when the model picked a home win (or draw, or away win), how often it was right.\n"
            "- **Recall**: of all real home wins (or draws, or away wins), how many the model picked.\n"
            "- **Minimum confidence**: only keep matches where the top probability is at least this.\n"
            "- **Temperature**: below 1 makes probabilities bolder, above 1 more cautious. 1 is what the model says.\n"
            "- **Log loss**: how wrong the probabilities are. Lower is better.\n\n"
            "Accuracy and precision are **results**, so you cannot set them directly. You set a target and "
            "the page finds how confident the model must be to have reached it.")
    variant = st.radio("Model", ["stats", "market"], horizontal=True,
                       format_func={"stats": "Statistics only", "market": "With pre-match odds"}.get)
    data = oof[oof.variant == variant]
    y = data.y.to_numpy(int)
    a, b = st.columns(2)
    temperature = a.slider("Temperature", 0.5, 2.0, 1.0, 0.05)
    minimum = b.slider("Minimum confidence", 0.0, 0.85, 0.0, 0.01)
    P = metrics.apply_temperature(data[["p_h", "p_d", "p_a"]].to_numpy(float), temperature)
    keep = P.max(1) >= minimum
    if not keep.any():
        st.warning("No match is that confident. Lower the slider.")
        return
    s = metrics.scores(P[keep], y[keep])
    for column, (label, value) in zip(st.columns(4), (
            ("Matches kept", f"{s['matches']:,} ({keep.mean():.0%})"), ("Accuracy", f"{s['accuracy']:.1%}"),
            ("Log loss", f"{s['log_loss']:.3f}"), ("Ranked probability score", f"{s['rps']:.3f}"))):
        column.metric(label, value, border=True)
    st.dataframe(pd.DataFrame([{
        "Outcome": name, "Times picked": s[f"picked_{k}"], "Precision": s[f"precision_{k}"],
        "Recall": s[f"recall_{k}"]} for name, k in zip(metrics.OUTCOMES, ("home", "draw", "away"))]),
        hide_index=True, column_config={c: st.column_config.NumberColumn(format="percent")
                                        for c in ("Precision", "Recall")})

    st.markdown("#### Set a target")
    a, b, c = st.columns(3)
    target_acc = a.slider("Target accuracy", 0.50, 0.90, 0.75, 0.01)
    target_prec = b.slider("Target precision", 0.50, 0.90, 0.70, 0.01)
    outcome = c.selectbox("Precision of", range(3), format_func=metrics.OUTCOMES.__getitem__)
    for label, target, which in (("accuracy", target_acc, None),
                                 (f"{metrics.OUTCOMES[outcome].lower()} precision", target_prec, outcome)):
        found = metrics.threshold_for(P, y, target, which)
        if found:
            st.success(f"For {target:.0%} {label}: keep confidence of at least {found['threshold']:.0%}. "
                       f"That is {found['picks']:,} past picks, {found['achieved']:.1%} achieved.")
        else:
            st.error(f"No confidence level with 30 or more past matches reaches {target:.0%} {label}.")
    st.caption("Past performance of a chosen cut-off tends to look a little better than future performance.")
    st.markdown("#### Is the model honest about its confidence?")
    st.dataframe(metrics.calibration(P, y), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ("Average said", "Actually happened")})


try:
    matches, preds, meta = table("matches"), table("predictions"), table("meta")
except Exception as exc:  # show the reason instead of a traceback
    st.error(f"No data yet. Run `python -m matchmodel.daily` first. ({escape(type(exc).__name__)}: {escape(str(exc))})")
    st.stop()

st.session_state.setdefault("prediction_animation_version", 0)
st.title("TOP 5 european football leagues Match Prediction")
st.caption("Explore club form, historical meetings and home-win / draw / away-win estimates.")

filters = st.columns([1.1, 1, 1])
league = filters[0].selectbox("League", sorted(matches.league.unique()),
                              format_func=lambda code: LEAGUE_NAMES.get(code, code),
                              key="league_filter", on_change=reset_team_filters)
season, teams = league_snapshot(matches, league)
league_preds = preds[preds.league == league]
upcoming_teams = set(league_preds.home) | set(league_preds.away)
if not upcoming_teams <= set(teams):  # a new season has started: use its clubs
    teams = sorted(upcoming_teams)
home = filters[1].selectbox("Home club", teams, key="home_team_filter", on_change=reset_away_if_same)
away_options = [team for team in teams if team != home]
if st.session_state.get("away_team_filter") not in away_options:
    st.session_state["away_team_filter"] = away_options[0]
away = filters[2].selectbox("Away club", away_options, key="away_team_filter")

logos, logo_error = load_team_logos(league)
if logo_error:
    st.warning(f"Club crests could not be loaded ({logo_error}); showing club initials instead.",
               icon=":material/image_not_supported:")

match_tab, track_tab = st.tabs(["Match preview", "Model track record"])

with match_tab:
    meetings = head_to_head_matches(matches, league, home, away)
    fixtures = league_preds[(league_preds.home == home) & (league_preds.away == away)]
    played = meetings[(meetings.season == season) & (meetings.home_team == home)]
    show_history = False
    if len(fixtures):  # not played yet: predict on click
        fixture = fixtures.iloc[0]
        label = season
        if fixture.scheduled:  # label by the fixture date, so August shows the new season
            day = pd.Timestamp(fixture.match_date)
            start = day.year if day.month >= 7 else day.year - 1
            label = f"{start}-{(start + 1) % 100:02d}"
        render_fixture_card(league, label, fixture, logos)
        show_history = render_prediction_controls(
            fixture, meetings, (league, home, away, str(meta.updated_utc.iloc[0])))
    elif len(played):
        st.session_state.pop("match_prediction", None)
        dates = ", ".join(pd.to_datetime(played.match_date).dt.strftime("%A, %d %B %Y"))
        st.warning(f"This matchup has already been played this season ({dates}). "
                   "The recorded score and match stats are shown instead of a prediction.",
                   icon=":material/event_available:")
        for _, match in played.iterrows():
            render_completed_match(match, logos)
        show_history = True
    else:
        st.info("No prediction is available for this pairing yet.")
    if show_history:
        render_previous_results(meetings, home, away, logos)

with track_tab:
    record_tab(table("oof"))

st.caption(f"Model probabilities are estimates, not guarantees. 18+ · Please gamble responsibly. "
           f"Data updated {pd.Timestamp(meta.updated_utc.iloc[0]).tz_convert('Africa/Lagos'):%d %b %Y %H:%M} WAT.")