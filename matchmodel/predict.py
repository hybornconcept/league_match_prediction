"""Predict upcoming fixtures (batched).

  python -m matchmodel.predict --home Barcelona --away "Real Madrid" --date 2027-01-10
  python -m matchmodel.predict --fixtures fixtures.csv --out predictions.csv
"""
import argparse
import difflib
import re
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .features import build, devig
from .models import blend

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/matches.parquet"
MODEL = ROOT / "models/match_model_v2.joblib"
ODDS = (("odds_h", "odds_avg_h"), ("odds_d", "odds_avg_d"), ("odds_a", "odds_avg_a"),
        ("over25", "odds_avg_over25"), ("under25", "odds_avg_under25"))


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


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _fixture_rows(history, fixtures):
    both = pd.concat([history[["match_date", "league", f"{s}_team", f"{s}_team_id"]]
                     .set_axis(["date", "league", "team", "id"], axis=1) for s in ("home", "away")])
    latest = both.sort_values("date").groupby("team")[["league", "id"]].last()
    names, ids, leagues = list(latest.index), latest.id.to_dict(), latest.league.to_dict()
    last_result = history.loc[history.ftr.isin(["H", "D", "A"]), "match_date"].max()
    rows = []
    for n, f in enumerate(fixtures):
        # a fixture that states its league may include a newly promoted club with no history yet
        new_ok = bool(f.get("league"))
        h, a = (t if new_ok and t not in ids else find_team(t, names) for t in (f["home"], f["away"]))
        date = pd.Timestamp(f["date"]).normalize()
        if h == a:
            raise ValueError("A team cannot play itself.")
        lg_h, lg_a = leagues.get(h, f.get("league")), leagues.get(a, f.get("league"))
        if not new_ok and lg_h != lg_a:
            raise ValueError(f"{h} ({lg_h}) and {a} ({lg_a}) are in different leagues; "
                             "the model is only valid for league matches.")
        if date < last_result:
            raise ValueError(f"Fixture date {date.date()} is before the latest result ({last_result.date()}).")
        row = {"match_id": f"~fixture_{n:05d}", "league": f.get("league") or lg_h, "season": season_of(date),
               "match_date": date, "home_team": h, "away_team": a,
               "home_team_id": ids.get(h, _slug(h)), "away_team_id": ids.get(a, _slug(a)), "ftr": None}
        for key, col in ODDS:
            v = f.get(key)
            row[col] = np.nan if v is None or pd.isna(v) else float(v)
        rows.append(row)
    return pd.DataFrame(rows)


def predict(fixtures, data=DATA, model=MODEL):
    """fixtures: list of dicts {home, away, date[, league, odds_h, odds_d, odds_a, over25, under25]}."""
    if not fixtures:
        return pd.DataFrame()
    art = _load(str(model), Path(model).stat().st_mtime)
    history = pd.read_parquet(data) if isinstance(data, (str, Path)) else data
    new = _fixture_rows(history, fixtures)
    df, F, S = build(pd.concat([history, new], ignore_index=True))
    pos = pd.Series(df.index, index=df.match_id).loc[new.match_id].to_numpy()
    has_odds = np.array([not np.isnan(devig(*o)[0]) for o in
                         new[["odds_avg_h", "odds_avg_d", "odds_avg_a"]].to_numpy(float)])
    P = np.zeros((len(new), 3))
    for variant, mask in (("market", has_odds), ("stats", ~has_odds)):
        if mask.any():
            a, idx = art[variant], pos[mask]
            X = F.iloc[idx][a["columns"]]
            P[mask] = blend([m.predict(X, S[idx]) for m in a["models"].values()], a["weights"])
    out = []
    for fx, p, odds in zip(new.itertuples(), P, has_odds):
        h, d, w = percentages(p)
        top = p.max()
        double = max((p[0] + p[1], f"{fx.home_team} or draw"), (p[1] + p[2], f"{fx.away_team} or draw"),
                     (p[0] + p[2], "either team to win"))
        out.append({"date": fx.match_date.date().isoformat(), "league": fx.league,
                    "home": fx.home_team, "away": fx.away_team,
                    "home_win_%": h, "draw_%": d, "away_win_%": w,
                    "pick": [f"{fx.home_team} win", "Draw", f"{fx.away_team} win"][int(p.argmax())],
                    "confidence": "STRONG" if top >= .70 else "GOOD" if top >= .60 else "OPEN",
                    "double_chance": double[1], "double_chance_%": round(100 * double[0], 1),
                    "model": "with odds" if odds else "stats only"})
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
