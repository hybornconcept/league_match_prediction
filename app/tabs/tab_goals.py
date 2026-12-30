"""Tab 2: goals markets (over/under 2.5 goals, both teams to score)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from common import (load_team_logos, match_filters, render_fixture_card, season_label, show_crest_warning, table,
                    when)
from matchmodel.metrics import goals_summary
from utils import head_to_head_matches

TITLES = {"over25": "Over 2.5 goals", "btts": "Both teams to score"}
PERCENT = dict(format="%.1f%%", min_value=0, max_value=100)


def market_card(title: str, yes: str, no: str, chance: float) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.progress(chance / 100, text=f"**{yes}** · {chance:.1f}%")
        st.progress(1 - chance / 100, text=f"**{no}** · {100 - chance:.1f}%")
        lean, strength = (yes, chance) if chance >= 50 else (no, 100 - chance)
        badge = "green" if strength >= 65 else "orange" if strength >= 55 else "gray"
        st.badge(f"Leans {lean}" if strength >= 55 else "Too close to call", color=badge)


def recent_goals(meetings: pd.DataFrame) -> None:
    with st.container(border=True):
        st.markdown("#### :material/history: What happened in past meetings")
        if meetings.empty:
            st.info("These clubs have no recorded meetings.")
            return
        total, both = meetings.fthg + meetings.ftag, (meetings.fthg > 0) & (meetings.ftag > 0)
        for column, (label, value) in zip(st.columns(3), (
                ("Over 2.5 goals", f"{int((total >= 3).sum())} of {len(meetings)}"),
                ("Both teams scored", f"{int(both.sum())} of {len(meetings)}"),
                ("Goals per match", f"{total.mean():.2f}"))):
            column.metric(label, value, border=True)


def upcoming_table(rows: pd.DataFrame) -> None:
    soon = rows[rows.scheduled].sort_values(["match_date", "kickoff_utc"]).head(20)
    if soon.empty:
        return
    with st.container(border=True):
        st.markdown("#### :material/calendar_month: Next matches in this league")
        st.dataframe(
            pd.DataFrame({"Match": soon.home + " v " + soon.away, "Date": soon.match_date,
                          "Expected goals": soon.exp_home + soon.exp_away,
                          "Over 2.5": soon.over25_pct, "Both score": soon.btts_pct}),
            hide_index=True, width="stretch",
            column_config={"Date": st.column_config.DateColumn(format="ddd DD MMM"),
                           "Expected goals": st.column_config.NumberColumn(format="%.2f"),
                           "Over 2.5": st.column_config.ProgressColumn(color="violet", **PERCENT),
                           "Both score": st.column_config.ProgressColumn(color="blue", **PERCENT)})


def reliability(oof: pd.DataFrame) -> None:
    with st.expander("How reliable is this? Tests on seasons the model had not seen"):
        results = goals_summary(oof)
        for column, (name, r) in zip(st.columns(2), results.items()):
            with column.container(border=True):
                st.markdown(f"**{TITLES[name]}**")
                a, b = st.columns(2)
                a.metric("Model correct", f"{r['accuracy']:.1%}")
                b.metric("Guessing the usual", f"{r['usual_accuracy']:.1%}")
                st.caption(f"{r['matches']:,} matches. Better than the league's usual rate in "
                           f"{r['seasons_better']} of {r['seasons']} seasons.")
                if name == "over25":
                    better = r["model_log_loss_same_matches"] < r["book_log_loss"]
                    st.caption("Probabilities are " + ("more" if better else "less")
                               + " accurate than the bookmakers' odds.")
        st.caption("The gain over simply guessing the usual outcome is small. Treat these as a guide, not a tip.")


def render() -> None:
    st.markdown("### :material/sports_score: Goals markets")
    st.caption("How many goals to expect, and whether both sides are likely to score.")
    matches, preds, goals, oof = table("matches"), table("predictions"), table("markets"), table("markets_oof")
    league, season, home, away = match_filters("goals", matches, preds)
    if goals.empty:
        st.info("Goals figures are not ready yet. Run the daily update: `python -m matchmodel.daily`.",
                icon=":material/hourglass_empty:")
        return
    logos, logo_error = load_team_logos(league)
    show_crest_warning(logo_error)
    passed = {name: r["passes"] for name, r in goals_summary(oof).items()}
    meetings = head_to_head_matches(matches, league, home, away)
    pair = goals[(goals.league == league) & (goals.home == home) & (goals.away == away)]
    played = meetings[(meetings.season == season) & (meetings.home_team == home)]

    if len(pair):
        fixture = pair.iloc[0]
        render_fixture_card(league, season_label(season, fixture), fixture, logos, key="goals-fixture-card")
        signature = (league, home, away)
        if st.button("Predict goals", key="goals_predict", type="primary", icon=":material/sports_score:",
                     width="stretch"):
            st.session_state.goals_signature = signature
        if st.session_state.get("goals_signature") == signature:
            left, right = st.columns(2)
            for column, name, yes, no, column_name in ((left, "over25", "Over 2.5", "Under 2.5", "over25_pct"),
                                                       (right, "btts", "Yes", "No", "btts_pct")):
                with column:
                    if passed.get(name):
                        market_card(TITLES[name], yes, no, float(fixture[column_name]))
                    else:
                        st.warning(f"{TITLES[name]} is hidden: in testing it did not beat the league's usual rate.")
            a, b = st.columns(2)
            a.metric(f"Expected goals · {home}", f"{fixture.exp_home:.2f}", border=True)
            b.metric(f"Expected goals · {away}", f"{fixture.exp_away:.2f}", border=True)
        else:
            st.info("Press **Predict goals** to see the figures.", icon=":material/lock_clock:")
    elif len(played):
        for _, match in played.iterrows():
            total = int(match.fthg + match.ftag)
            st.success(f"Already played: {home} {int(match.fthg)} – {int(match.ftag)} {away}. "
                       f"{'Over' if total >= 3 else 'Under'} 2.5 goals. Both teams scored: "
                       f"{'yes' if min(match.fthg, match.ftag) > 0 else 'no'}.")
            st.caption(when(match))
    else:
        st.info("No goals figures for this pairing yet.")

    recent_goals(meetings)
    upcoming_table(goals[goals.league == league])
    reliability(oof)