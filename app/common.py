"""Shared by every tab: data loading, club crests, match filters and small widgets."""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from matchmodel import store
from utils import LEAGUE_NAMES, fetch_team_logos, league_snapshot, team_initials, team_logo_url


def secret(name: str, default=None):
    """A value from Streamlit secrets, else from the environment (.env)."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except FileNotFoundError:
        pass
    return os.environ.get(name, default)


for _key in ("GCP_PROJECT", "BQ_DATASET"):
    if secret(_key):
        os.environ[_key] = secret(_key)


@st.cache_data(ttl="30m", show_spinner="Loading match data...")
def table(name: str) -> pd.DataFrame:
    credentials = secret("gcp_service_account")
    return store.read(name, dict(credentials) if credentials else None)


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


def match_filters(prefix: str, matches: pd.DataFrame, preds: pd.DataFrame) -> tuple[str, str, str, str]:
    """League / home / away pickers, placed inside the tab that calls this. Returns (league, season, home, away)."""
    first, second, third = st.columns([1.1, 1, 1])
    league = first.selectbox("League", sorted(matches.league.unique()), key=f"{prefix}_league",
                             format_func=lambda code: LEAGUE_NAMES.get(code, code))
    season, teams = league_snapshot(matches, league)
    upcoming = preds[preds.league == league]
    clubs = set(upcoming.home) | set(upcoming.away)
    if not clubs <= set(teams):  # a new season has started: use its clubs
        teams = sorted(clubs)
    home_key, away_key = f"{prefix}_home_{league}", f"{prefix}_away_{league}"
    home = second.selectbox("Home club", teams, key=home_key)
    others = [team for team in teams if team != home]
    if st.session_state.get(away_key) not in others:
        st.session_state[away_key] = others[0]
    away = third.selectbox("Away club", others, key=away_key)
    return league, season, home, away


def show_crest_warning(error: str | None) -> None:
    if error:
        st.caption(":material/image_not_supported: Club crests could not be loaded; showing initials.")


def season_label(season: str, fixture: pd.Series) -> str:
    """Label by the fixture date, so an August fixture shows the new season."""
    if not fixture.scheduled:
        return season
    day = pd.Timestamp(fixture.match_date)
    start = day.year if day.month >= 7 else day.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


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


def render_fixture_card(league: str, season: str, fixture: pd.Series, logos: dict,
                        key: str = "fixture-card") -> None:
    with st.container(border=True, key=key):
        st.markdown(f"#### :material/stadium: {LEAGUE_NAMES.get(league, league)}  ·  {season}")
        render_matchup_header(fixture.home, fixture.away, logos,
                              "### :material/sports_soccer:", "VS", show_roles=True)
        st.caption(f":material/event: Match date · {when(fixture)}" if fixture.scheduled else
                   ":material/event: Date not announced yet (estimate from current form)")


def disclaimer() -> str:
    """The warning line with the time the data was last refreshed."""
    updated = pd.Timestamp(table("meta").updated_utc.iloc[0]).tz_convert("Africa/Lagos")
    return ("Model probabilities are estimates, not guarantees. 18+ · Please gamble responsibly. "
            f"Data updated {updated:%d %b %Y %H:%M} WAT.")