"""Reusable match-data, asset, and presentation helpers for the Streamlit app."""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from datetime import date, timedelta
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = next(
    (
        path
        for path in (
            PROJECT_ROOT / "data/processed/matches.parquet",
            PROJECT_ROOT / "data/matches.parquet",
        )
        if path.exists()
    ),
    PROJECT_ROOT / "data/processed/matches.parquet",
)
MODEL_PATH = PROJECT_ROOT / "models/match_model_v2.joblib"
REPORT_PATH = PROJECT_ROOT / "reports/matchmodel_evaluation.json"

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
    [class*="st-key-prediction-results-"], .probability-meter-fill {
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
COMPARISON_STAT_COLUMNS = MATCH_STAT_DEFINITIONS[2:]
KPI_SPECS = (
    (":material/sports_soccer:", "Back-tested matches"),
    (":material/target:", "Overall pick hit rate"),
    (":material/verified:", "Hit rate at 70%+ confidence"),
)
EVALUATION_COLUMN_MAP = {
    "min_prob": "Minimum confidence",
    "picks": "Picks",
    "share": "Share of matches",
    "hit_rate": "Observed hit rate",
    "stated": "Average stated probability",
}


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def load_match_history(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def forecast_window_date(df: pd.DataFrame) -> date | None:
    completed = df.loc[df.ftr.isin(["H", "D", "A"]), "match_date"]
    if completed.empty:
        return None
    return max(date.today(), pd.Timestamp(completed.max()).date() + timedelta(days=7))


def league_snapshot(df: pd.DataFrame, league: str) -> tuple[str, list[str]]:
    league_df = df.loc[df.league.eq(league)]
    latest_season = str(league_df.season.max())
    latest = league_df.loc[league_df.season.eq(latest_season)]
    return latest_season, sorted(set(latest.home_team) | set(latest.away_team))


def evaluation_summary(
    report_path: Path = REPORT_PATH,
) -> tuple[list[tuple[str, str, str]], pd.DataFrame]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    confidence = pd.DataFrame(report["stats"]["confidence"])
    overall = confidence.loc[confidence.min_prob.eq(0)].iloc[0]
    strong = confidence.loc[confidence.min_prob.ge(0.7)].iloc[0]
    values = (
        f"{int(overall.picks):,}",
        f"{overall.hit_rate:.1%}",
        f"{strong.hit_rate:.1%}",
    )
    kpis = [(icon, label, value) for (icon, label), value in zip(KPI_SPECS, values)]
    display = confidence[list(EVALUATION_COLUMN_MAP)].rename(
        columns=EVALUATION_COLUMN_MAP
    )
    return kpis, display


def run_prediction(
    home: str, away: str, fixture_date: str, history_df: pd.DataFrame
) -> dict[str, object]:
    """Lazily load model dependencies so non-prediction UI renders stay fast."""
    from matchmodel.predict import predict

    fixture: dict[str, object] = {"home": home, "away": away, "date": fixture_date}
    return predict([fixture], data=history_df).iloc[0].to_dict()


def normalize_team_name(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name)
    normalized = normalized.encode("ascii", "ignore").decode("ascii").casefold()
    return " ".join(
        re.sub(r"[^a-z0-9]+", " ", normalized.replace("&", " and ")).split()
    )


def team_initials(team: str) -> str:
    return "".join(part[0] for part in team.split()[:2]).upper() or "FC"


def team_logo_url(team: str, logos: dict[str, str]) -> str | None:
    normalized = normalize_team_name(team)
    for alias in (team, *TEAM_LOGO_ALIASES.get(normalized, ())):
        if logo := logos.get(normalize_team_name(alias)):
            return logo
    match = difflib.get_close_matches(normalized, logos, n=1, cutoff=0.9)
    return logos[match[0]] if match else None


def fetch_team_logos(league: str) -> tuple[dict[str, str], str | None]:
    """Load public ESPN crest URLs, returning a visible error for the UI on failure."""
    try:
        response = requests.get(
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ESPN_LEAGUES[league]}/teams",
            timeout=(3, 8),
        )
        response.raise_for_status()
        teams = response.json()["sports"][0]["leagues"][0]["teams"]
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
            slug = team.get("slug", "")
            aliases = (
                team.get("displayName", ""),
                team.get("shortDisplayName", ""),
                team.get("name", ""),
                slug.rsplit(".", 1)[-1].replace("_", " ") if "." in slug else "",
            )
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


def head_to_head_matches(
    matches: pd.DataFrame, league: str, home: str, away: str
) -> pd.DataFrame:
    pair = (
        ((matches.home_team == home) & (matches.away_team == away))
        | ((matches.home_team == away) & (matches.away_team == home))
    )
    return (
        matches.loc[
            matches.league.eq(league) & pair & matches.ftr.isin(["H", "D", "A"])
        ]
        .sort_values("match_date", ascending=False)
        .copy()
    )


def head_to_head_summary(
    matches: pd.DataFrame, home: str, away: str
) -> dict[str, int]:
    is_home = matches.home_team.eq(home)
    ftr = matches.ftr
    return {
        "matches": len(matches),
        "home_wins": int(((is_home & ftr.eq("H")) | (~is_home & ftr.eq("A"))).sum()),
        "draws": int(ftr.eq("D").sum()),
        "away_wins": int(((~is_home & ftr.eq("H")) | (is_home & ftr.eq("A"))).sum()),
    }


def head_to_head_comparison_rows(
    matches: pd.DataFrame, home: str, away: str
) -> list[tuple[str, float, float]]:
    if matches.empty:
        return []
    summary = head_to_head_summary(matches, home, away)
    is_home = matches.home_team.eq(home).to_numpy()
    hg = matches.fthg.to_numpy(dtype=float, na_value=np.nan)
    ag = matches.ftag.to_numpy(dtype=float, na_value=np.nan)
    home_gf = np.where(is_home, hg, ag)
    away_gf = np.where(is_home, ag, hg)
    home_goals = float(np.nansum(home_gf))
    away_goals = float(np.nansum(away_gf))

    rows: list[tuple[str, float, float]] = [
        ("Wins", summary["home_wins"], summary["away_wins"]),
        ("Draws", summary["draws"], summary["draws"]),
        ("Losses", summary["away_wins"], summary["home_wins"]),
        ("Goals scored", home_goals, away_goals),
        ("Goals conceded", away_goals, home_goals),
        ("Avg goals / match", home_goals / len(matches), away_goals / len(matches)),
        ("Clean sheets", int((away_gf == 0).sum()), int((home_gf == 0).sum())),
    ]
    for label, home_col, away_col, _ in COMPARISON_STAT_COLUMNS:
        if home_col in matches and away_col in matches:
            h_arr = matches[home_col].to_numpy(dtype=float, na_value=np.nan)
            a_arr = matches[away_col].to_numpy(dtype=float, na_value=np.nan)
            h_vals = np.where(is_home, h_arr, a_arr)
            a_vals = np.where(is_home, a_arr, h_arr)
            if not np.isnan(h_vals).all() and not np.isnan(a_vals).all():
                rows.append((label, float(np.nansum(h_vals)), float(np.nansum(a_vals))))
    return rows


def head_to_head_goal_trend_rows(
    matches: pd.DataFrame,
) -> list[tuple[str, float, float]]:
    if matches.empty:
        return []
    totals = matches["fthg"].to_numpy() + matches["ftag"].to_numpy()
    total_matches = len(matches)
    rows = [
        (f"Over {t:.1f} goals", total_matches - over, over)
        for t in (0.5, 1.5, 2.5, 3.5)
        for over in (int((totals > t).sum()),)
    ]
    btts = int(((matches.fthg > 0) & (matches.ftag > 0)).sum())
    rows.append(("Both teams scored", total_matches - btts, btts))
    return rows


def _format_metric(value: float) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.2f}"


def comparison_metrics_html(
    rows: list[tuple[str, float, float]],
    left_label: str,
    right_label: str,
) -> str:
    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px">'
        f'<i style="width:8px;height:8px;background:{color};border-radius:2px"></i>'
        f"{escape(name)}</span>"
        for name, color in ((left_label, "#a78bfa"), (right_label, "#f1f5f9"))
    )
    metric_rows = []
    for label, left_val, right_val in rows:
        total = abs(left_val) + abs(right_val)
        left_w = 50 if total == 0 else 100 * abs(left_val) / total
        left_txt, right_txt = _format_metric(left_val), _format_metric(right_val)
        safe_label = escape(label)
        metric_rows.append(
            f'<section style="padding:8px 0;border-bottom:1px solid #303644">'
            f'<div style="text-align:center;text-transform:uppercase;letter-spacing:.06em;'
            f'font-size:11px;font-weight:700;color:#d9deea;background:#11151d;'
            f'padding:3px 6px;border-radius:4px;margin-bottom:4px">{safe_label}</div>'
            f'<div role="img" aria-label="{safe_label}: {escape(left_label)} {left_txt}, '
            f'{escape(right_label)} {right_txt}" style="position:relative;display:flex;'
            f'width:100%;height:22px;overflow:hidden;border-radius:5px;background:#18222b">'
            f'<span style="width:{left_w:.3f}%;background:#a78bfa"></span>'
            f'<span style="width:{100 - left_w:.3f}%;background:#f1f5f9"></span>'
            f'<span style="position:absolute;left:5px;top:50%;transform:translateY(-50%);'
            f'padding:1px 4px;border-radius:3px;background:#745bb8;color:#fff;'
            f'font-size:12px;font-weight:700">{left_txt}</span>'
            f'<span style="position:absolute;right:5px;top:50%;transform:translateY(-50%);'
            f'padding:1px 4px;border-radius:3px;background:#f1f5f9;color:#171923;'
            f'font-size:12px;font-weight:700">{right_txt}</span>'
            f"</div></section>"
        )
    return (
        f'<div style="color:#f4f5f8">'
        f'<div style="display:flex;justify-content:center;gap:18px;'
        f'font-size:12px;margin:0 0 6px">{legend}</div>'
        f'{"".join(metric_rows)}</div>'
    )


def probability_summary_html(
    result: dict[str, object], home: str, away: str
) -> str:
    outcomes = (
        ("HOME", f"Home win · {home}", f"{home} win", float(result["home_win_%"]), "#a78bfa"),
        ("DRAW", "Draw", "Draw", float(result["draw_%"]), "#f1f5f9"),
        ("AWAY", f"Away win · {away}", f"{away} win", float(result["away_win_%"]), "#745bb8"),
    )
    bars = [
        f'<section style="margin:0 0 13px">'
        f'<div style="font-size:10px;font-weight:700;letter-spacing:.08em;'
        f'text-transform:uppercase;color:#d9deea;margin-bottom:4px">'
        f"{escape(bar_label)} probability</div>"
        f'<div role="img" aria-label="{escape(bar_label)}: {prob:.1f}%" '
        f'style="position:relative;width:100%;height:32px;border-radius:4px;'
        f'background:#d9dbe0;overflow:hidden">'
        f'<span class="probability-meter-fill" style="display:block;position:absolute;'
        f'inset:0 auto 0 0;width:{min(max(prob, 0), 100):.2f}%;'
        f'background:repeating-linear-gradient(135deg,rgba(15,18,24,.2) 0 3px,'
        f'transparent 3px 7px),{color}"></span>'
        f'<strong style="position:absolute;left:7px;top:50%;transform:translateY(-50%);'
        f'padding:1px 4px;border-radius:3px;background:{color};'
        f'color:{"#171923" if color == "#f1f5f9" else "#fff"};'
        f'font-size:16px;line-height:1.1">{prob:.1f}%</strong></div></section>'
        for _, bar_label, _, prob, color in outcomes
    ]

    pie_specs = (
        *((code, short_label, prob, color) for code, _, short_label, prob, color in outcomes),
        ("DC", str(result.get("double_chance", "Double chance")), float(result["double_chance_%"]), "#c4b5fd"),
    )
    pies = [
        f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px;min-width:0">'
        f'<div role="img" aria-label="{escape(label)} probability: {prob:.1f}%" '
        f'style="position:relative;width:70px;height:70px;max-width:100%;border-radius:50%;'
        f'background:conic-gradient({color} 0% {pct:.2f}%,#303744 {pct:.2f}% 100%)">'
        f'<div style="position:absolute;inset:5px;display:flex;flex-direction:column;'
        f'align-items:center;justify-content:center;border-radius:50%;'
        f'background:#0e1117;color:#f4f5f8">'
        f'<strong style="font-size:12px">{prob:.1f}%</strong>'
        f'<span style="font-size:7px;letter-spacing:.04em;color:#aeb4c0">{code}</span>'
        f"</div></div>"
        f'<span style="font-size:9px;text-align:center;color:#b8becb">{escape(label)}</span>'
        f"</div>"
        for code, label, prob, color in pie_specs
        for pct in (min(max(prob, 0), 100),)
    ]

    details = (
        ("PICK", str(result["pick"])),
        ("CONFIDENCE", str(result["confidence"]).title()),
        ("MODEL", str(result["model"]).title()),
    )
    detail_html = '<span aria-hidden="true" style="color:#737b89">|</span>'.join(
        f'<span style="display:inline-flex;align-items:center;gap:6px">'
        f'<span style="padding:3px 6px;border-radius:3px;background:#a78bfa;color:#171923;'
        f'text-align:center;font-size:9px;font-weight:800;letter-spacing:.06em">{key}</span>'
        f'<strong style="color:#f1f5f9;font-size:11px">{escape(val)}</strong></span>'
        for key, val in details
    )
    return (
        f'<div style="color:#f4f5f8">{"".join(bars)}'
        f'<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));'
        f'gap:6px;padding:6px 0 10px">{"".join(pies)}</div>'
        f'<div style="display:flex;align-items:center;justify-content:center;'
        f'flex-wrap:wrap;gap:6px 8px;border-top:1px solid #303644;'
        f'padding:10px 0 2px">{detail_html}</div></div>'
    )


def available_match_stats(match: pd.Series) -> list[tuple[str, str, str, int]]:
    return [
        definition
        for definition in MATCH_STAT_DEFINITIONS
        if definition[1] in match.index
        and definition[2] in match.index
        and (pd.notna(match[definition[1]]) or pd.notna(match[definition[2]]))
    ]


def match_stats_html(
    match: pd.Series, stats: list[tuple[str, str, str, int]]
) -> str:
    rows = []
    for label, home_key, away_key, decimals in stats:
        home_val, away_val = match[home_key], match[away_key]
        home_num = 0.0 if pd.isna(home_val) else float(home_val)
        away_num = 0.0 if pd.isna(away_val) else float(away_val)
        scale = max(home_num, away_num)
        home_w = 40 * home_num / scale if scale else 0.0
        away_w = 40 * away_num / scale if scale else 0.0
        home_txt = "—" if pd.isna(home_val) else f"{home_num:.{decimals}f}"
        away_txt = "—" if pd.isna(away_val) else f"{away_num:.{decimals}f}"
        safe_label = escape(label)
        rows.append(
            f'<div style="margin:0 0 12px">'
            f'<div style="display:grid;grid-template-columns:1fr 3fr 1fr;'
            f'align-items:baseline;font-weight:700;margin-bottom:4px">'
            f"<span>{escape(home_txt)}</span>"
            f'<span style="text-align:center">{safe_label}</span>'
            f'<span style="text-align:right">{escape(away_txt)}</span></div>'
            f'<div role="img" aria-label="{safe_label}: home {escape(home_txt)}, '
            f'away {escape(away_txt)}" style="position:relative;height:8.8px;'
            f'border-radius:999px;background:#132a34;overflow:hidden">'
            f'<span style="position:absolute;left:{50 - home_w:.3f}%;width:{home_w:.3f}%;'
            f'height:100%;background:#a78bfa;border-radius:999px 0 0 999px"></span>'
            f'<span style="position:absolute;left:50%;width:{away_w:.3f}%;'
            f'height:100%;background:#f1f5f9;border-radius:0 999px 999px 0"></span>'
            f'<span style="position:absolute;left:calc(50% - 2px);top:-1px;'
            f'width:4px;height:10.8px;background:#f1f5f9"></span></div></div>'
        )
    return f'<div style="color:#edf0f7">{"".join(rows)}</div>'
