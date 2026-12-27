"""Turn matches + schedule + model into the small tables the app reads."""
from datetime import date
from itertools import permutations
import pandas as pd
from .predict import predict, season_of


def build_tables(matches, events, odds, model, today=None):
    today = pd.Timestamp(today or date.today()).normalize()
    season = season_of(today)
    played = matches[matches.ftr.isin(["H", "D", "A"])].copy()
    last = played.match_date.max()
    key = ["league", "season", "home_team", "away_team"]
    events = events.copy()
    events["season"] = [season_of(d) for d in events.match_date]
    events = events.sort_values("match_date").drop_duplicates(key, keep="last")   # a replayed match wins

    # results: venue added; finished matches football-data has not published yet are included
    info = events[key + ["venue", "kickoff_utc"]].rename(columns={"kickoff_utc": "espn_kickoff"})
    results = played.merge(info, on=key, how="left")
    results["kickoff_utc"] = results.espn_kickoff.fillna(results.kickoff_utc)
    results = results.drop(columns="espn_kickoff")
    results["stats_pending"] = False
    done = set(map(tuple, played[key].to_numpy()))
    fresh = events[events.completed.astype(bool) & (events.season == season)]
    fresh = fresh[[tuple(k) not in done for k in fresh[key].to_numpy()]]
    if len(fresh):
        extra = fresh[key + ["match_date", "kickoff_utc", "venue", "fthg", "ftag"]].copy()
        extra["ftr"] = ["H" if h > a else "D" if h == a else "A" for h, a in zip(extra.fthg, extra.ftag)]
        extra["match_id"] = season + "_" + extra.league + "_" + extra.home_team + "_" + extra.away_team
        extra["stats_pending"] = True
        results = pd.concat([results, extra], ignore_index=True)
        done |= set(map(tuple, extra[key].to_numpy()))

    # upcoming: every pairing still to be played this season, scheduled date where known
    current = events[events.season == season]
    planned = {(r.league, r.home_team, r.away_team): r for r in current.itertuples()
               if not r.completed and not r.off and r.match_date >= max(today, last)}
    priced = {(r.league, r.home_team, r.away_team): r for r in odds.itertuples()
              if r.match_date >= max(today, last)}
    fallback_date = max(today, last) + pd.Timedelta(days=7)
    fixtures, extra_cols = [], []
    for league in sorted(set(played.league)):
        frames = [f[(f.league == league) & (f.season == season)] for f in (played, current)]
        teams = sorted({t for f in frames for c in ("home_team", "away_team") for t in f[c]})
        for home, away in permutations(teams, 2):
            if (league, season, home, away) in done:
                continue
            e, o = planned.get((league, home, away)), priced.get((league, home, away))
            when = e.match_date if e else o.match_date if o else fallback_date
            fx = {"league": league, "home": home, "away": away, "date": when}
            if o:
                fx |= {k: getattr(o, k) for k in ("odds_h", "odds_d", "odds_a", "over25", "under25")}
            fixtures.append(fx)
            extra_cols.append({"scheduled": bool(e or o), "venue": e.venue if e else None,
                               "kickoff_utc": e.kickoff_utc if e else pd.NaT})
    preds = predict(fixtures, data=matches, model=model)
    if len(preds):
        preds = preds.rename(columns=lambda c: c.replace("_%", "_pct"))
        preds = pd.concat([preds, pd.DataFrame(extra_cols)], axis=1)
        preds["match_date"] = pd.to_datetime(preds.pop("date"))
        preds["kickoff_utc"] = pd.to_datetime(preds.kickoff_utc, utc=True)
    results["kickoff_utc"] = pd.to_datetime(results.kickoff_utc, utc=True)
    return results.reset_index(drop=True), preds
