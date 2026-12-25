"""Reusable match-data and presentation helpers for the Streamlit app."""

from __future__ import annotations

from html import escape

import pandas as pd

APP_STYLES = """
<style>
@keyframes match-card-enter {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
[class*="st-key-prediction-results-"] {
    animation: match-card-enter 650ms cubic-bezier(.2,.75,.25,1) both;
}
[data-testid="stMainBlockContainer"], .stMainBlockContainer {
    box-sizing: border-box;
    width: 80vw !important;
    max-width: 80vw !important;
    margin-left: auto;
    margin-right: auto;
}
@keyframes probability-meter-fill {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
}
.probability-meter-fill {
    transform-origin: left;
    animation: probability-meter-fill 900ms cubic-bezier(.2,.75,.25,1) 140ms both;
}
.st-key-prediction-right-panel {
    box-sizing: border-box;
    border-left: 1px solid #38404d;
    padding-left: 1.25rem;
}
[class*="st-key-match-stats-"] {
    width: 68%;
    max-width: 68%;
    margin-left: auto;
    margin-right: auto;
}
@media (prefers-reduced-motion: reduce) {
    [class*="st-key-prediction-results-"] {
        animation: none;
    }
    .probability-meter-fill {
        animation: none;
    }
}
@media (max-width: 760px) {
    [data-testid="stMainBlockContainer"], .stMainBlockContainer {
        width: 94vw !important;
        max-width: 94vw !important;
    }
    [class*="st-key-match-stats-"] {
        width: 100%;
        max-width: 100%;
    }
    .st-key-prediction-right-panel {
        border-left: 0;
        border-top: 1px solid #38404d;
        padding: 1rem 0 0;
    }
}
</style>
"""

MATCH_STAT_DEFINITIONS = (
    ("Expected goals (xG)", "home_xg", "away_xg", 2),
    ("Ball possession", "home_possession", "away_possession", 0),
    ("Total shots", "home_shots", "away_shots", 0),
    ("Shots on target", "home_sot", "away_sot", 0),
    ("Corners", "home_corners", "away_corners", 0),
    ("Fouls", "home_fouls", "away_fouls", 0),
    ("Yellow cards", "home_yellow", "away_yellow", 0),
    ("Red cards", "home_red", "away_red", 0),
)


def head_to_head_matches(
    matches: pd.DataFrame, league: str, home: str, away: str
) -> pd.DataFrame:
    pair = (
        ((matches.home_team == home) & (matches.away_team == away))
        | ((matches.home_team == away) & (matches.away_team == home))
    )
    completed = matches.ftr.isin(["H", "D", "A"])
    return (
        matches.loc[matches.league.eq(league) & pair & completed]
        .sort_values("match_date", ascending=False)
        .copy()
    )


def head_to_head_summary(
    matches: pd.DataFrame, home: str, away: str
) -> dict[str, int]:
    home_wins = (
        ((matches.home_team == home) & (matches.ftr == "H"))
        | ((matches.away_team == home) & (matches.ftr == "A"))
    )
    away_wins = (
        ((matches.home_team == away) & (matches.ftr == "H"))
        | ((matches.away_team == away) & (matches.ftr == "A"))
    )
    return {
        "matches": len(matches),
        "home_wins": int(home_wins.sum()),
        "draws": int(matches.ftr.eq("D").sum()),
        "away_wins": int(away_wins.sum()),
    }


def _team_total(
    matches: pd.DataFrame, team: str, home_stat: str, away_stat: str
) -> float | None:
    if home_stat not in matches or away_stat not in matches:
        return None
    values = pd.concat(
        [
            matches.loc[matches.home_team.eq(team), home_stat],
            matches.loc[matches.away_team.eq(team), away_stat],
        ]
    ).dropna()
    return float(values.sum()) if not values.empty else None


def head_to_head_comparison_rows(
    matches: pd.DataFrame, home: str, away: str
) -> list[tuple[str, float, float]]:
    summary = head_to_head_summary(matches, home, away)
    total_matches = summary["matches"]
    home_goals = _team_total(matches, home, "fthg", "ftag") or 0
    away_goals = _team_total(matches, away, "fthg", "ftag") or 0
    home_clean_sheets = int(
        (
            ((matches.home_team == home) & (matches.ftag == 0))
            | ((matches.away_team == home) & (matches.fthg == 0))
        ).sum()
    )
    away_clean_sheets = int(
        (
            ((matches.home_team == away) & (matches.ftag == 0))
            | ((matches.away_team == away) & (matches.fthg == 0))
        ).sum()
    )
    rows = [
        ("Wins", summary["home_wins"], summary["away_wins"]),
        ("Draws", summary["draws"], summary["draws"]),
        ("Losses", summary["away_wins"], summary["home_wins"]),
        ("Goals scored", home_goals, away_goals),
        ("Goals conceded", away_goals, home_goals),
        (
            "Avg goals / match",
            home_goals / total_matches,
            away_goals / total_matches,
        ),
        ("Clean sheets", home_clean_sheets, away_clean_sheets),
    ]
    for label, home_stat, away_stat in (
        ("Total shots", "home_shots", "away_shots"),
        ("Shots on target", "home_sot", "away_sot"),
        ("Corners", "home_corners", "away_corners"),
        ("Fouls", "home_fouls", "away_fouls"),
        ("Yellow cards", "home_yellow", "away_yellow"),
        ("Red cards", "home_red", "away_red"),
    ):
        home_total = _team_total(matches, home, home_stat, away_stat)
        away_total = _team_total(matches, away, home_stat, away_stat)
        if home_total is not None and away_total is not None:
            rows.append((label, home_total, away_total))
    return rows


def head_to_head_goal_trend_rows(
    matches: pd.DataFrame,
) -> list[tuple[str, float, float]]:
    if matches.empty:
        return []
    totals = matches[["fthg", "ftag"]].sum(axis=1)
    match_count = len(matches)
    rows = [
        (
            f"Over {threshold:.1f} goals",
            match_count - int((totals > threshold).sum()),
            int((totals > threshold).sum()),
        )
        for threshold in (0.5, 1.5, 2.5, 3.5)
    ]
    btts = int(((matches.fthg > 0) & (matches.ftag > 0)).sum())
    rows.append(("Both teams scored", match_count - btts, btts))
    return rows


def comparison_metrics_html(
    rows: list[tuple[str, float, float]],
    left_label: str,
    right_label: str,
) -> str:
    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px">'
        f'<i style="width:8px;height:8px;background:{color};'
        f'border-radius:2px"></i>{escape(name)}</span>'
        for name, color in (
            (left_label, "#a78bfa"),
            (right_label, "#f1f5f9"),
        )
    )
    metric_rows = []
    for label, left_value, right_value in rows:
        total = abs(left_value) + abs(right_value)
        left_width = 50 if total == 0 else 100 * abs(left_value) / total
        right_width = 100 - left_width
        metric_rows.append(
            f"""
            <section style="padding:8px 0;border-bottom:1px solid #303644">
              <div style="text-align:center;text-transform:uppercase;
                          letter-spacing:.06em;font-size:11px;font-weight:700;
                          color:#d9deea;background:#11151d;padding:3px 6px;
                          border-radius:4px;margin-bottom:4px">
                {escape(label)}
              </div>
              <div role="img"
                   aria-label="{escape(label)}: {escape(left_label)} "
                              "{_format_metric(left_value)}, "
                              "{escape(right_label)} {_format_metric(right_value)}"
                   style="position:relative;display:flex;width:100%;height:22px;
                          overflow:hidden;border-radius:5px;background:#18222b">
                <span style="width:{left_width:.3f}%;background:#a78bfa"></span>
                <span style="width:{right_width:.3f}%;background:#f1f5f9"></span>
                <span style="position:absolute;left:5px;top:50%;
                             transform:translateY(-50%);padding:1px 4px;
                             border-radius:3px;background:#745bb8;color:#fff;
                             font-size:12px;font-weight:700">
                  {_format_metric(left_value)}
                </span>
                <span style="position:absolute;right:5px;top:50%;
                             transform:translateY(-50%);padding:1px 4px;
                             border-radius:3px;background:#f1f5f9;color:#171923;
                             font-size:12px;font-weight:700">
                  {_format_metric(right_value)}
                </span>
              </div>
            </section>
            """
        )
    return f"""
    <div style="color:#f4f5f8">
      <div style="display:flex;justify-content:center;gap:18px;
                  font-size:12px;margin:0 0 6px">{legend}</div>
      {''.join(metric_rows)}
    </div>
    """


def probability_summary_html(
    result: dict[str, object], home: str, away: str
) -> str:
    outcomes = [
        ("Home win", home, float(result["home_win_%"]), "#a78bfa"),
        ("Draw", "Draw", float(result["draw_%"]), "#f1f5f9"),
        ("Away win", away, float(result["away_win_%"]), "#745bb8"),
    ]
    probability_rows = []
    for outcome, team, probability, color in outcomes:
        label = outcome if outcome == "Draw" else f"{outcome} · {team}"
        text_color = "#171923" if color == "#f1f5f9" else "#fff"
        probability_rows.append(
            f"""
            <section style="margin:0 0 13px">
              <div style="font-size:10px;font-weight:700;letter-spacing:.08em;
                          text-transform:uppercase;color:#d9deea;margin-bottom:4px">
                {escape(label)} probability
              </div>
              <div role="img" aria-label="{escape(label)}: {probability:.1f}%"
                   style="position:relative;width:100%;height:32px;
                          border-radius:4px;background:#d9dbe0;overflow:hidden">
                <span class="probability-meter-fill"
                      style="display:block;position:absolute;inset:0 auto 0 0;
                             width:{min(max(probability, 0), 100):.2f}%;
                             background:repeating-linear-gradient(
                               135deg,rgba(15,18,24,.2) 0 3px,
                               transparent 3px 7px),{color}">
                </span>
                <strong style="position:absolute;left:7px;top:50%;
                               transform:translateY(-50%);padding:1px 4px;
                               border-radius:3px;background:{color};
                               color:{text_color};font-size:16px;line-height:1.1">
                  {probability:.1f}%
                </strong>
              </div>
            </section>
            """
        )

    home_probability = float(result["home_win_%"])
    draw_probability = float(result["draw_%"])
    away_probability = float(result["away_win_%"])
    double_chance_probability = float(result["double_chance_%"])
    pie_charts = []
    for code, label, probability, color in (
        ("HOME", f"{home} win", home_probability, "#a78bfa"),
        ("DRAW", "Draw", draw_probability, "#f1f5f9"),
        ("AWAY", f"{away} win", away_probability, "#745bb8"),
        ("1X", "Double chance", double_chance_probability, "#c4b5fd"),
    ):
        percentage = min(max(probability, 0), 100)
        pie_charts.append(
            f"""
            <div style="display:flex;flex-direction:column;align-items:center;
                        gap:4px;min-width:0">
              <div role="img"
                   aria-label="{escape(label)} probability: {probability:.1f}%"
                   style="position:relative;width:70px;height:70px;
                          max-width:100%;border-radius:50%;
                          background:conic-gradient(
                            {color} 0% {percentage:.2f}%,
                            #303744 {percentage:.2f}% 100%)">
                <div style="position:absolute;inset:5px;display:flex;
                            flex-direction:column;align-items:center;
                            justify-content:center;border-radius:50%;
                            background:#0e1117;color:#f4f5f8">
                  <strong style="font-size:12px">{probability:.1f}%</strong>
                  <span style="font-size:7px;letter-spacing:.04em;
                               color:#aeb4c0">{code}</span>
                </div>
              </div>
              <span style="font-size:9px;text-align:center;color:#b8becb">
                {escape(label)}
              </span>
            </div>
            """
        )

    confidence = escape(str(result["confidence"]).title())
    pick = escape(str(result["pick"]))
    model = escape(str(result["model"]).title())
    details = (
        ("Pick", pick),
        ("Confidence", confidence),
        ("Model", model),
    )
    detail_parts = []
    for index, (label, value) in enumerate(details):
        if index:
            detail_parts.append(
                '<span aria-hidden="true" style="color:#737b89">|</span>'
            )
        detail_parts.append(
            f"""
            <span style="display:inline-flex;align-items:center;gap:6px">
              <span style="padding:3px 6px;border-radius:3px;
                           background:#a78bfa;color:#171923;text-align:center;
                           font-size:9px;font-weight:800;letter-spacing:.06em">
                {label.upper()}
              </span>
              <strong style="color:#f1f5f9;font-size:11px">{value}</strong>
            </span>
            """
        )
    detail_rows = "".join(detail_parts)
    return f"""
    <div style="color:#f4f5f8">
      {''.join(probability_rows)}
      <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));
                  gap:6px;padding:6px 0 10px">
        {''.join(pie_charts)}
      </div>
      <div style="display:flex;align-items:center;justify-content:center;
                  flex-wrap:wrap;gap:6px 8px;border-top:1px solid #303644;
                  padding:10px 0 2px">
        {detail_rows}
      </div>
    </div>
    """


def _format_metric(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.2f}"


def available_match_stats(match: pd.Series) -> list[tuple[str, str, str, int]]:
    return [
        definition
        for definition in MATCH_STAT_DEFINITIONS
        if definition[1] in match.index
        and definition[2] in match.index
        and (
            pd.notna(match[definition[1]])
            or pd.notna(match[definition[2]])
        )
    ]


def comparison_bar_html(
    label: str,
    home_display: str,
    away_display: str,
    home_width: float,
    away_width: float,
) -> str:
    label = escape(label)
    home_display = escape(home_display)
    away_display = escape(away_display)
    return f"""
    <div role="img"
         aria-label="{label}: home {home_display}, away {away_display}"
         style="position:relative;height:8.8px;margin:0 0 12px;
                border-radius:999px;background:#132a34;overflow:hidden">
      <span style="position:absolute;left:{50 - home_width:.3f}%;
                   width:{home_width:.3f}%;height:100%;
                   background:#a78bfa;border-radius:999px 0 0 999px">
      </span>
      <span style="position:absolute;left:50%;
                   width:{away_width:.3f}%;height:100%;
                   background:#f1f5f9;border-radius:0 999px 999px 0">
      </span>
      <span style="position:absolute;left:calc(50% - 2px);top:-1px;
                   width:4px;height:10.8px;background:#f1f5f9">
      </span>
    </div>
    """