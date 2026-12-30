"""Tab 1: match preview (win / draw / loss)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from common import (load_team_logos, match_filters, render_fixture_card, render_matchup_header, render_team_badge,
                    season_label, show_crest_warning, table, when)
from utils import (available_match_stats, comparison_metrics_html, head_to_head_comparison_rows,
                   head_to_head_goal_trend_rows, head_to_head_matches, match_stats_html, probability_summary_html)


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
                if pd.notna(match.venue):
                    st.caption(match.venue, text_alignment="center")
        st.divider()
        st.markdown("#### :material/analytics: Head-to-head stats")
        st.caption(f"Team comparison across {len(meetings)} meetings.")
        _, chart_column, _ = st.columns([0.5, 3, 0.5])
        chart_column.html(comparison_metrics_html(
            head_to_head_comparison_rows(meetings, home, away), home, away))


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


def render() -> None:
    matches, preds, meta = table("matches"), table("predictions"), table("meta")
    st.session_state.setdefault("prediction_animation_version", 0)
    league, season, home, away = match_filters("preview", matches, preds)
    logos, logo_error = load_team_logos(league)
    show_crest_warning(logo_error)

    meetings = head_to_head_matches(matches, league, home, away)
    fixtures = preds[(preds.league == league) & (preds.home == home) & (preds.away == away)]
    played = meetings[(meetings.season == season) & (meetings.home_team == home)]
    show_history = False
    if len(fixtures):  # not played yet: predict on click
        fixture = fixtures.iloc[0]
        render_fixture_card(league, season_label(season, fixture), fixture, logos)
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