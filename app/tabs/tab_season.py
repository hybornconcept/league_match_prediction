"""Tab 3, season track record: this season's played matches, with what the model predicted and what happened.

"Saved before kickoff" rows come from predictions_log. Other matches use the back-test ("oof"): a model
trained only on earlier seasons, seeing only what was known before match day. The two are always labelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from common import table
from utils import LEAGUE_NAMES

KEY = ["league", "season", "home_team", "away_team"]
NAMES = ("Home win", "Draw", "Away win")
LIVE, BACKTEST = "Saved before kickoff", "Back-test"


def make_row(game, probs, trend, source, predicted_on) -> dict:
    pick = int(np.argmax(probs))
    actual = 0 if game.fthg > game.ftag else 1 if game.fthg == game.ftag else 2
    return {
        "Match": f"{game.home_team} v {game.away_team}", "code": game.league,
        "Date": pd.Timestamp(game.match_date), "Score": f"{int(game.fthg)} – {int(game.ftag)}",
        "Predicted": [NAMES[pick]], "Confidence": float(probs[pick]), "Trend": trend,
        "Actual": [NAMES[actual]], "Result": ["Correct" if pick == actual else "Missed"],
        "Home %": float(probs[0]), "Draw %": float(probs[1]), "Away %": float(probs[2]),
        "Source": [source], "Predicted on": predicted_on,
    }


def saved_before_kickoff(log: pd.DataFrame, results: pd.DataFrame) -> dict:
    """{match key: row} using the last prediction logged before kickoff."""
    if log.empty:
        return {}
    log = log.rename(columns={"home": "home_team", "away": "away_team"})
    day = pd.to_datetime(log.match_date)
    start = day.dt.year - (day.dt.month < 7)
    log["season"] = start.astype(str) + "-" + ((start + 1) % 100).astype(str).str.zfill(2)
    log["predicted_at"] = pd.to_datetime(log.predicted_at, utc=True)
    joined = log.drop(columns=["match_date", "kickoff_utc"]).astype({c: str for c in KEY}).merge(results, on=KEY)

    # honesty rule: anything saved at or after kickoff does not count
    midnight = pd.to_datetime(joined.match_date).dt.tz_localize("Africa/Lagos").dt.tz_convert("UTC")
    kickoff = pd.to_datetime(joined.kickoff_utc, utc=True).fillna(midnight)
    joined = joined[joined.predicted_at < kickoff].sort_values("predicted_at")

    rows = {}
    for key, group in joined.groupby(KEY, sort=False):
        last = group.iloc[-1]
        probs = [last.home_win_pct, last.draw_pct, last.away_win_pct]
        column = ("home_win_pct", "draw_pct", "away_win_pct")[int(np.argmax(probs))]
        trend = group[column].astype(float).tolist()
        rows[key] = make_row(last, probs, trend * 2 if len(trend) == 1 else trend, LIVE,
                             last.predicted_at.tz_convert("Africa/Lagos").tz_localize(None))
    return rows


def build_record(log: pd.DataFrame, matches: pd.DataFrame, oof: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per match played this season. A saved prediction always wins over the back-test."""
    results = matches.dropna(subset=["fthg", "ftag"])
    results = results[results.season == matches.season.max()].astype({c: str for c in KEY})
    rows = saved_before_kickoff(log, results)
    if oof is not None and len(oof):
        stats = oof[oof.variant == "stats"][["match_id", "p_h", "p_d", "p_a"]]
        for game in results.merge(stats, on="match_id").itertuples():
            key = tuple(getattr(game, c) for c in KEY)
            if key not in rows:
                probs = [100 * game.p_h, 100 * game.p_d, 100 * game.p_a]
                rows[key] = make_row(game, probs, None, BACKTEST, pd.NaT)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(list(rows.values())).sort_values("Date", ascending=False, ignore_index=True)


def render_record(log: pd.DataFrame, matches: pd.DataFrame, oof: pd.DataFrame, league_names: dict[str, str]) -> None:
    record = build_record(log, matches, oof)
    if record.empty:
        st.info("No match has been played this season yet.", icon=":material/hourglass_empty:")
        return

    with st.container(border=True, key="live-record-card"):
        title, chooser = st.columns([3, 1], vertical_alignment="center")
        title.markdown(f"**This season ({matches.season.max()})**")
        title.caption("Played matches only, newest first.")
        codes = sorted(record.code.unique())
        chosen = chooser.selectbox("League filter", ["All", *codes], key="record_league",
                                   format_func=lambda c: "All leagues" if c == "All" else league_names.get(c, c),
                                   label_visibility="collapsed")
        view = record if chosen == "All" else record[record.code == chosen]
        hit = view.Result.str[0].eq("Correct")

        for column, (label, value) in zip(st.columns(3), (
                ("Matches", f"{len(view):,}"), ("Correct picks", f"{hit.sum():,}"),
                ("Accuracy", f"{hit.mean():.1%}"))):
            column.metric(label, value, border=True)
        live = view.Source.str[0].eq(LIVE)
        st.caption(f":material/verified: {live.sum():,} saved before kickoff · :material/history: "
                   f"{(~live).sum():,} back-test (worked out afterwards by a model trained only on earlier seasons, "
                   "using what was known before match day; statistics only).")
        if len(view) < 100:
            st.caption(f":material/info: Only {len(view)} matches so far, too few to judge the model.")

        view = view.assign(League=[[league_names.get(c, c)] for c in view.code])
        percent = dict(format="%.1f%%", min_value=0, max_value=100)
        st.dataframe(
            view, hide_index=True, width="stretch", height=min(38 * (len(view) + 1) + 2, 600),
            column_order=["Match", "League", "Date", "Score", "Predicted", "Confidence", "Trend",
                          "Actual", "Result", "Source", "Home %", "Draw %", "Away %", "Predicted on"],
            column_config={
                "Match": st.column_config.TextColumn(pinned=True),
                "Source": st.column_config.MultiselectColumn(options=[LIVE, BACKTEST], color=["green", "gray"]),
                "League": st.column_config.MultiselectColumn(
                    options=list(league_names.values()),
                    color=["violet", "blue", "green", "orange", "red"][:len(league_names)]),
                "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Predicted": st.column_config.MultiselectColumn(
                    options=["Home win", "Draw", "Away win"], color=["violet", "gray", "blue"]),
                "Actual": st.column_config.MultiselectColumn(
                    options=["Home win", "Draw", "Away win"], color=["violet", "gray", "blue"]),
                "Result": st.column_config.MultiselectColumn(options=["Correct", "Missed"], color=["green", "red"]),
                "Confidence": st.column_config.ProgressColumn(color="auto", **percent),
                "Trend": st.column_config.LineChartColumn(
                    "Trend", y_min=0, y_max=100, color="auto",
                    help="Chance given to the predicted outcome, one point per daily update"),
                "Home %": st.column_config.ProgressColumn(color="violet", **percent),
                "Draw %": st.column_config.ProgressColumn(color="gray", **percent),
                "Away %": st.column_config.ProgressColumn(color="blue", **percent),
                "Predicted on": st.column_config.DatetimeColumn(format="DD MMM, HH:mm"),
            })


def render() -> None:
    render_record(table("predictions_log"), table("matches"), table("oof"), LEAGUE_NAMES)