"""Predict upcoming fixtures.

  python -m matchmodel.predict --home Barcelona --away "Real Madrid" --date 2027-01-10
  python -m matchmodel.predict --home Arsenal --away Chelsea --date 2027-01-03 --odds 1.95 3.6 3.9
  python -m matchmodel.predict --fixtures fixtures.csv --out predictions.csv
"""
import argparse
import difflib
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .features import build, devig
from .models import blend

ROOT = Path(__file__).resolve().parents[1]
DATA = next((p for p in (ROOT / "data/processed/matches.parquet", ROOT / "data/matches.parquet") if p.exists()),
            ROOT / "data/processed/matches.parquet")
MODEL = ROOT / "models/match_model_v2.joblib"


@lru_cache(maxsize=1)
def _load(model_path, mtime):
    return joblib.load(model_path)


def season_of(date):
    start = date.year if date.month >= 7 else date.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def percentages(p, places=1):
    """Round to `places` decimals so the three numbers add to exactly 100."""
    units = 100 * 10 ** places
    raw = np.asarray(p, float) / np.sum(p) * units
    low = np.floor(raw).astype(int)
    for i in np.argsort(raw - low)[::-1][: units - low.sum()]:
        low[i] += 1
    return [round(v / 10 ** places, places) for v in low.tolist()]


def find_team(name, names):
    lookup = {n.lower(): n for n in names}
    if name.strip().lower() in lookup:
        return lookup[name.strip().lower()]
    near = difflib.get_close_matches(name, names, n=3, cutoff=.5)
    raise ValueError(f"Unknown team '{name}'." + (f" Did you mean: {', '.join(near)}?" if near else ""))


def _fixture_rows(history, fixtures):
    names = sorted(set(history.home_team) | set(history.away_team))
    ids = dict(zip(history.home_team, history.home_team_id))
    league = history.sort_values("match_date").groupby("home_team").league.last()
    last_result = history.loc[history.ftr.isin(["H", "D", "A"]), "match_date"].max()
    rows = []
    for n, f in enumerate(fixtures):
        h, a = find_team(f["home"], names), find_team(f["away"], names)
        date = pd.Timestamp(f["date"]).normalize()
        if h == a:
            raise ValueError("A team cannot play itself.")
        if league[h] != league[a]:
            raise ValueError(f"{h} ({league[h]}) and {a} ({league[a]}) are in different leagues; "
                             "the model is only valid for league matches.")
        if date <= last_result:
            raise ValueError(f"Fixture date {date.date()} is not after the latest result ({last_result.date()}).")
        row = {"match_id": f"~fixture_{n:05d}", "league": league[h], "season": season_of(date),
               "match_date": date, "home_team": h, "away_team": a,
               "home_team_id": ids[h], "away_team_id": ids[a], "ftr": None}
        for key, col in (("odds_h", "odds_avg_h"), ("odds_d", "odds_avg_d"), ("odds_a", "odds_avg_a"),
                         ("over25", "odds_avg_over25"), ("under25", "odds_avg_under25")):
            v = f.get(key)
            row[col] = np.nan if v is None or pd.isna(v) else float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def predict(fixtures, data=DATA, model=MODEL):
    """fixtures: list of dicts {home, away, date[, odds_h, odds_d, odds_a, over25, under25]}."""
    if not fixtures:
        return pd.DataFrame()
    art = _load(str(model), Path(model).stat().st_mtime)
    history = pd.read_parquet(data) if isinstance(data, (str, Path)) else data
    new = _fixture_rows(history, fixtures)
    df, F, S = build(pd.concat([history, new], ignore_index=True))
    out = []
    for _, fx in new.iterrows():
        i = df.index[df.match_id == fx.match_id][0]
        has_odds = not any(np.isnan(devig(fx.odds_avg_h, fx.odds_avg_d, fx.odds_avg_a)))
        variant = "market" if has_odds else "stats"
        a = art[variant]
        X, seq = F.loc[[i], a["columns"]], S[[i]]
        p = blend([m.predict(X, seq) for m in a["models"].values()], a["weights"])[0]
        h, d, w = percentages(p)
        top = max(p)
        tier = "STRONG" if top >= .70 else "GOOD" if top >= .60 else "OPEN"
        double = max((p[0] + p[1], f"{fx.home_team} or draw"), (p[1] + p[2], f"{fx.away_team} or draw"),
                     (p[0] + p[2], "either team to win"))
        out.append({"date": fx.match_date.date().isoformat(), "league": fx.league,
                    "home": fx.home_team, "away": fx.away_team,
                    "home_win_%": h, "draw_%": d, "away_win_%": w,
                    "pick": [f"{fx.home_team} win", "Draw", f"{fx.away_team} win"][int(np.argmax(p))],
                    "confidence": tier, "double_chance": double[1], "double_chance_%": round(100 * double[0], 1),
                    "model": "with odds" if has_odds else "stats only"})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="Win / draw / loss probabilities")
    ap.add_argument("--home"); ap.add_argument("--away"); ap.add_argument("--date")
    ap.add_argument("--odds", nargs=3, type=float, metavar=("HOME", "DRAW", "AWAY"))
    ap.add_argument("--fixtures", help="CSV with columns home,away,date[,odds_h,odds_d,odds_a,over25,under25]")
    ap.add_argument("--out"); ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args()
    if args.fixtures:
        fx = pd.read_csv(args.fixtures).to_dict("records")
    elif args.home and args.away and args.date:
        fx = [{"home": args.home, "away": args.away, "date": args.date}]
        if args.odds:
            fx[0].update(zip(("odds_h", "odds_d", "odds_a"), args.odds))
    else:
        ap.error("give --fixtures FILE, or --home, --away and --date")
    try:
        res = predict(fx, data=args.data)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")
    if args.out:
        res.to_csv(args.out, index=False); print("wrote", args.out)
    else:
        print(res.T.to_string(header=False) if len(res) == 1 else res.to_string(index=False))


if __name__ == "__main__":
    main()
