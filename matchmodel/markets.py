"""Goals markets: over 2.5 goals and both teams to score (BTTS), from the Poisson goals model.

Back-test is walk-forward by season. A market is only shown in the app when it beats the
league's usual rate on seasons the model had not seen.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from .features import MARKET, build
from .models import Goals
from .predict import _fixture_rows

K = np.arange(11)
TOTAL = K[:, None] + K[None, :]
MARKETS = ("over25", "btts")


def grid_probabilities(lh, la, rho):
    """P(3+ goals) and P(both score) from the Dixon-Coles corrected score table."""
    M = poisson.pmf(K, lh[:, None])[:, :, None] * poisson.pmf(K, la[:, None])[:, None, :]
    M[:, 0, 0] *= 1 - lh * la * rho
    M[:, 0, 1] *= 1 + lh * rho
    M[:, 1, 0] *= 1 + la * rho
    M[:, 1, 1] *= 1 - rho
    M /= M.sum((1, 2), keepdims=True)
    return M[:, TOTAL >= 3].sum(1), M[:, 1:, 1:].sum((1, 2))


def _predict(model, X):
    Z = model.prep.transform(X)
    lh, la = model.h.predict(Z), model.a.predict(Z)
    return lh, la, *grid_probabilities(lh, la, model.rho)


def run(history: pd.DataFrame, fixtures: pd.DataFrame):
    """Return (markets table for unplayed fixtures, back-test table)."""
    rows = _fixture_rows(history, fixtures[["home", "away", "league"]].assign(date=fixtures.match_date)
                         .to_dict("records")) if len(fixtures) else history.iloc[0:0]
    df, F, S = build(pd.concat([history, rows], ignore_index=True))
    played = df.ftr.isin(["H", "D", "A"]).to_numpy()
    usable = played & ~df.is_burn_in.fillna(False).astype(bool).to_numpy()
    season = df.season.to_numpy().astype(str)
    goals = df[["fthg", "ftag"]].fillna(0).to_numpy(float)
    y = df.ftr.map({"H": 0, "D": 1, "A": 2}).fillna(0).to_numpy(int)
    truth = {"over25": (goals.sum(1) >= 3).astype(float), "btts": (goals.min(1) >= 1).astype(float)}
    cols = [c for c in F.columns if c not in MARKET]

    def fit(mask):
        return Goals().fit(F.loc[mask, cols], None, y[mask], goals[mask])

    over_odds = df.odds_avg_over25.to_numpy(float)
    under_odds = df.odds_avg_under25.to_numpy(float)
    bookmaker = (1 / over_odds) / (1 / over_odds + 1 / under_odds)

    folds = []
    for s in sorted(set(season[usable]))[1:]:
        train, test = usable & (season < s), usable & (season == s)
        _, _, over, btts = _predict(fit(train), F.loc[test, cols])
        fold = pd.DataFrame({"match_id": df.match_id[test].to_numpy(), "season": s,
                             "league": df.league[test].to_numpy(), "p_over25": over, "p_btts": btts,
                             "book_over25": bookmaker[test]})
        for name in MARKETS:
            fold[f"y_{name}"] = truth[name][test]
            rates = pd.Series(truth[name][train]).groupby(df.league[train].to_numpy()).mean()
            fold[f"base_{name}"] = fold.league.map(rates).astype(float)
        folds.append(fold)
    oof = pd.concat(folds, ignore_index=True)

    todo = df.match_id.isin(rows.match_id).to_numpy()
    table = pd.DataFrame(columns=["league", "home", "away", "exp_home", "exp_away", "over25_pct", "btts_pct"])
    if todo.any():
        lh, la, over, btts = _predict(fit(usable), F.loc[todo, cols])
        table = pd.DataFrame({"league": df.league[todo].to_numpy(), "home": df.home_team[todo].to_numpy(),
                              "away": df.away_team[todo].to_numpy(), "exp_home": lh.round(2),
                              "exp_away": la.round(2), "over25_pct": (100 * over).round(1),
                              "btts_pct": (100 * btts).round(1)})
    return table, oof