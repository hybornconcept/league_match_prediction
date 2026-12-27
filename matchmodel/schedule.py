"""Fixtures, venues and final scores from ESPN; pre-match odds from football-data.co.uk/fixtures.csv.

ESPN's feed is public but undocumented, so every failure here is reported and tolerated.
"""
import difflib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
ESPN = {"BL": "ger.1", "EPL": "eng.1", "L1": "fra.1", "LL": "esp.1", "SA": "ita.1"}
DIVS = {"E0": "EPL", "SP1": "LL", "D1": "BL", "I1": "SA", "F1": "L1"}
URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates={a:%Y%m}&limit=200"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
COLUMNS = ["league", "match_date", "kickoff_utc", "espn_home", "espn_away", "venue", "completed", "off",
           "fthg", "ftag", "event_id"]
# ESPN name -> football-data name, for the clubs whose names differ a lot
ALIASES = {
    "manchester city": "Man City", "manchester united": "Man United", "nottingham forest": "Nott'm Forest",
    "wolverhampton wanderers": "Wolves", "athletic club": "Ath Bilbao", "atletico madrid": "Ath Madrid",
    "rayo vallecano": "Vallecano", "real sociedad": "Sociedad", "real betis": "Betis", "celta vigo": "Celta",
    "espanyol": "Espanol", "deportivo alaves": "Alaves", "paris saint germain": "Paris SG",
    "borussia monchengladbach": "M'gladbach", "eintracht frankfurt": "Ein Frankfurt", "fc cologne": "FC Koln",
    "1 fc union berlin": "Union Berlin", "internazionale": "Inter", "ac milan": "Milan", "as roma": "Roma",
    "hellas verona": "Verona", "saint etienne": "St Etienne", "queens park rangers": "QPR",
}


def norm(name):
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def parse_events(payload, league):
    rows = []
    for event in payload.get("events", []):
        try:
            comp = event["competitions"][0]
            sides = {c["homeAway"]: c for c in comp["competitors"]}
            kickoff = pd.Timestamp(event["date"]).tz_convert("UTC")
            status = (event.get("status") or comp.get("status") or {}).get("type", {})
            done = bool(status.get("completed"))
            off = status.get("name", "") in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED")
            rows.append({
                "league": league,
                "match_date": kickoff.tz_convert("Europe/London").tz_localize(None).normalize(),
                "kickoff_utc": kickoff,
                "espn_home": sides["home"]["team"]["displayName"], "espn_away": sides["away"]["team"]["displayName"],
                "venue": (comp.get("venue") or event.get("venue") or {}).get("fullName"),
                "completed": done and not off, "off": off,
                "fthg": float(sides["home"]["score"]) if done and not off else None,
                "ftag": float(sides["away"]["score"]) if done and not off else None,
                "event_id": str(event.get("id") or f"{league}|{event['date']}|{sides['home']['team']['displayName']}"),
            })
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            print(f"skipped one malformed ESPN event ({type(exc).__name__}: {exc})")
    return rows


def _months(start, end):
    day = start.replace(day=1)
    while day <= end:
        following = (day + timedelta(days=32)).replace(day=1)
        yield day, following - timedelta(days=1)
        day = following


def fetch_start(matches, have_store, backfill=False, today=None):
    """Where ESPN fetching begins: a week before the latest result on file, never from the first season
    unless asked. With no stored events yet, the current season's start (needed for this season's venues)."""
    today = today or date.today()
    if backfill:
        return date(2020, 8, 1)
    last = matches.loc[matches.ftr.isin(["H", "D", "A"]), "match_date"].max().date()
    recent = min(last, today) - timedelta(days=7)
    if have_store:
        return recent
    return min(recent, date(today.year - (today.month < 7), 8, 1))


def fetch_espn(start, today=None, get=requests.get):
    """Matches from `start` to the end of this season, one request per league per month."""
    today = today or date.today()
    end = date(today.year + (today.month >= 7), 6, 30)

    def one(job):
        league, a, b = job
        try:
            response = get(URL.format(code=ESPN[league], a=a, b=b), timeout=20)
            response.raise_for_status()
            return parse_events(response.json(), league), None
        except (requests.RequestException, ValueError) as exc:
            code = getattr(getattr(exc, "response", None), "status_code", "")
            return [], f"{league} {a:%Y-%m}: {type(exc).__name__} {code}"

    jobs = [(lg, a, b) for lg in ESPN for a, b in _months(start, end)]
    print(f"ESPN: {len(jobs)} requests from {start:%b %Y}")
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, jobs))
    errors = [e for _, e in results if e]
    if errors:
        print(f"ESPN: {len(errors)} of {len(jobs)} requests failed, e.g. {errors[:3]}")
    return pd.DataFrame([r for rows, _ in results for r in rows], columns=COLUMNS)


def update_events(matches, today=None, root=ROOT, get=requests.get, backfill=False):
    """Add newly fetched events to the stored ones (newer copy of a match wins)."""
    path = Path(root) / "data/processed/espn_events.parquet"
    old = pd.read_parquet(path) if path.exists() else None
    new = fetch_espn(fetch_start(matches, old is not None, backfill, today), today, get)
    frames = [f for f in (old, new) if f is not None and len(f)]
    if not frames:
        return new
    events = pd.concat(frames, ignore_index=True).drop_duplicates("event_id", keep="last")
    events["kickoff_utc"] = pd.to_datetime(events.kickoff_utc, utc=True)
    events = events.sort_values(["match_date", "league", "espn_home"], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(path, index=False)
    return events


def map_names(events, matches, overrides=None):
    """Return {(league, espn name): football-data name}.

    Played matches teach the mapping (same league, date and score), then exact / alias / close spelling.
    """
    played = matches[matches.ftr.isin(["H", "D", "A"])]
    by_key = defaultdict(list)
    for r in played.itertuples():
        by_key[(r.league, r.match_date.normalize(), int(r.fthg), int(r.ftag))].append((r.home_team, r.away_team))
    votes = defaultdict(Counter)
    for e in events[events.completed.astype(bool)].itertuples():
        for shift in (0, -1, 1):
            hit = by_key.get((e.league, e.match_date + pd.Timedelta(days=shift), int(e.fthg), int(e.ftag)), [])
            if len(hit) == 1:
                votes[(e.league, e.espn_home)][hit[0][0]] += 1
                votes[(e.league, e.espn_away)][hit[0][1]] += 1
            if hit:
                break
    mapping = {k: c.most_common(1)[0][0] for k, c in votes.items()
               if c.most_common(1)[0][1] >= 3 and c.most_common(1)[0][1] / sum(c.values()) >= .7}

    known = {lg: sorted(set(g.home_team) | set(g.away_team)) for lg, g in matches.groupby("league")}
    every = pd.concat([events[["league", "espn_home"]].set_axis(["league", "name"], axis=1),
                       events[["league", "espn_away"]].set_axis(["league", "name"], axis=1)]).drop_duplicates()
    for league, name in every.itertuples(index=False):
        names = known.get(league, [])
        lookup = {norm(n): n for n in names}
        key = norm(name)
        short = re.sub(r"^(fc|afc|ac|as|ssc|sc|rc|cf|ud|cd|vfl|vfb|tsg|sv|1) | (fc|afc|cf|sc)$", "", key)
        if override := (overrides or {}).get(name):
            mapping[(league, name)] = override
        elif (league, name) not in mapping:
            direct = lookup.get(key) or ALIASES.get(key) or lookup.get(short) or ALIASES.get(short)
            if not direct:
                taken = {v for k, v in mapping.items() if k[0] == league}
                near = difflib.get_close_matches(short, [n for n in lookup if lookup[n] not in taken], n=1, cutoff=.75)
                inside = [n for n in lookup if lookup[n] not in taken and re.search(rf"\b{re.escape(n)}\b", key)]
                direct = lookup[near[0]] if near else lookup[inside[0]] if len(inside) == 1 else None
            if direct:
                mapping[(league, name)] = direct
    return mapping


def fetch_odds(get=requests.get):
    """Upcoming matches with market-average odds. Empty table if the file cannot be read."""
    columns = ["league", "match_date", "home_team", "away_team", "odds_h", "odds_d", "odds_a", "over25", "under25"]
    try:
        response = get(FIXTURES_URL, timeout=30)
        response.raise_for_status()
        raw = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig", errors="replace")))
        raw = raw[raw["Div"].isin(DIVS)]
        out = pd.DataFrame({"league": raw["Div"].map(DIVS),
                            "match_date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
                            "home_team": raw["HomeTeam"].str.strip(), "away_team": raw["AwayTeam"].str.strip()})
        for name, source in zip(columns[4:], ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5")):
            out[name] = pd.to_numeric(raw.get(source), errors="coerce")
        return out[columns].reset_index(drop=True)
    except (requests.RequestException, ValueError, KeyError) as exc:
        print(f"fixtures.csv unavailable ({type(exc).__name__}: {exc}); predictions will not use odds")
        return pd.DataFrame(columns=columns)


def load_schedule(matches, today=None, root=ROOT, get=requests.get, backfill=False):
    events = update_events(matches, today, root, get, backfill)
    events = events.copy()
    path = Path(root) / "data/team_names.json"
    mapping = map_names(events, matches, json.loads(path.read_text()) if path.exists() else None)
    for side in ("home", "away"):
        names = [mapping.get((lg, n)) for lg, n in zip(events.league, events[f"espn_{side}"])]
        events[f"{side}_team"] = [m or n for m, n in zip(names, events[f"espn_{side}"])]
    unknown = sorted({n for k in ("home", "away") for lg, n in zip(events.league, events[f"espn_{k}"])
                      if (lg, n) not in mapping})
    if unknown:
        print("ESPN names not matched (add to data/team_names.json if not new clubs):", unknown)
    return events, fetch_odds(get)
