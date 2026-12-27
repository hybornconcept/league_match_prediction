"""Daily retraining: same walk-forward method as notebook 02.  python -m matchmodel.train [--force]

Fast because: nothing happens if no result changed, and finished seasons' folds are cached.
Safe because: a new model replaces the old one only if it passes the quality gate.
"""
import hashlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .features import build, MARKET
from .metrics import scores, confidence_table
from .models import MODELS, blend, fit_blend

ROOT = Path(__file__).resolve().parents[1]
CACHE = "models/oof_cache.joblib"
VARIANTS = ("stats", "market")


def fingerprint(df):
    """Changes when any result, statistic or pre-match odd changes, or when the model code changes."""
    cols = ["match_id", "match_date", "ftr", "fthg", "ftag", "home_shots", "away_shots", "home_sot", "away_sot",
            "home_corners", "away_corners", "odds_avg_h", "odds_avg_d", "odds_avg_a"]
    text = df[cols].sort_values("match_id").astype(str).to_csv(index=False)
    code = "".join((ROOT / f"matchmodel/{n}.py").read_text(encoding="utf-8") for n in ("features", "models", "train"))
    return hashlib.sha256((text + code).encode()).hexdigest()


def train(data=None, root=ROOT, force=False):
    root = Path(root)
    raw = pd.read_parquet(data or root / "data/processed/matches.parquet")
    model_path, oof_path = root / "models/match_model_v2.joblib", root / "data/processed/oof.parquet"
    old = joblib.load(model_path) if model_path.exists() else {}
    stamp = fingerprint(raw)
    if not force and old.get("fingerprint") == stamp and oof_path.exists():
        print("no new results: keeping the current model")
        return False

    df, F, S = build(raw)
    usable = (~df.is_burn_in.astype(bool) & df.ftr.isin(["H", "D", "A"])).to_numpy()
    season = df.season.to_numpy().astype(str)
    y = df.ftr.map({"H": 0, "D": 1, "A": 2}).fillna(0).to_numpy(int)
    goals = df[["fthg", "ftag"]].to_numpy(float)
    seasons = sorted(set(season[usable]))
    oof_seasons, report_seasons = seasons[1:], seasons[2:]
    cache = joblib.load(root / CACHE) if (root / CACHE).exists() else {}
    used, oof = {}, {v: {} for v in VARIANTS}

    def fit(mask, cols):
        return {n: M().fit(F.loc[mask, cols], S[mask], y[mask], goals[mask]) for n, M in MODELS.items()}

    for v in VARIANTS:
        cols = [c for c in F.columns if v == "market" or c not in MARKET]
        for s in oof_seasons:
            key = (v, s, fingerprint(df[season <= s]))
            if key not in cache:
                te = usable & (season == s)
                models = fit(usable & (season < s), cols)
                cache[key] = {n: m.predict(F.loc[te, cols], S[te]) for n, m in models.items()}
                print("trained fold", v, s, flush=True)
            used[key] = cache[key]
            oof[v][s] = cache[key]

    def stacked(v, ss):
        return ([np.vstack([oof[v][e][n] for e in ss]) for n in MODELS],
                np.concatenate([y[usable & (season == e)] for e in ss]))

    rows, report = [], {}
    for v in VARIANTS:
        preds = []
        for s in report_seasons:
            w = fit_blend(*stacked(v, [e for e in oof_seasons if e < s]))   # weights from earlier seasons only
            P = blend([oof[v][s][n] for n in MODELS], w)
            te = usable & (season == s)
            preds.append(P)
            rows.append(pd.DataFrame({"variant": v, "season": s, "league": df.league[te].to_numpy(),
                                      "match_id": df.match_id[te].to_numpy(), "match_date": df.match_date[te].to_numpy(),
                                      "y": y[te], "p_h": P[:, 0], "p_d": P[:, 1], "p_a": P[:, 2]}))
        P = np.vstack(preds)
        t = np.concatenate([y[usable & (season == s)] for s in report_seasons])
        report[v] = {"confidence": confidence_table(P, t).to_dict("records"), "overall": scores(P, t)}

    # quality gate
    mask = usable & np.isin(season, report_seasons)
    base = np.bincount(y[usable], minlength=3) / usable.sum()
    baseline = scores(np.tile(base, (mask.sum(), 1)), y[mask])["log_loss"]
    new_score = report["stats"]["overall"]["log_loss"]
    if new_score > baseline - .03 or new_score > old.get("score", 9) + .005:
        message = f"quality gate failed: log loss {new_score:.4f}, previous {old.get('score')}, baseline {baseline:.4f}"
        if old:
            raise RuntimeError(message + " (old model kept)")
        raise RuntimeError(message)

    bundle = {"fingerprint": stamp, "score": new_score, "trained_through": str(df.match_date[usable].max().date())}
    for v in VARIANTS:
        cols = [c for c in F.columns if v == "market" or c not in MARKET]
        bundle[v] = {"models": fit(usable, cols), "weights": fit_blend(*stacked(v, oof_seasons)), "columns": cols}

    for folder in ("models", "reports", "data/processed"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    joblib.dump(used, root / CACHE, compress=1)
    joblib.dump(bundle, model_path, compress=3)
    pd.concat(rows, ignore_index=True).to_parquet(oof_path, index=False)
    (root / "reports/matchmodel_evaluation.json").write_text(json.dumps(report, indent=1))
    print(f"model updated: trained through {bundle['trained_through']}, log loss {new_score:.4f}")
    return True


if __name__ == "__main__":
    train(force="--force" in sys.argv)
