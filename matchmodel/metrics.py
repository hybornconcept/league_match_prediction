"""Scores used by training and by the sliders in the app (numpy and pandas only)."""
import numpy as np
import pandas as pd

OUTCOMES = ("Home win", "Draw", "Away win")


def apply_temperature(P, t):
    """t < 1 makes probabilities bolder, t > 1 more cautious, t = 1 leaves them as they are."""
    Q = np.clip(P, 1e-9, 1) ** (1 / t)
    return Q / Q.sum(1, keepdims=True)


def scores(P, y):
    pick = P.argmax(1)
    cp, ct = P.cumsum(1), np.eye(3)[y].cumsum(1)
    out = {"matches": int(len(y)), "accuracy": float((pick == y).mean()) if len(y) else np.nan,
           "log_loss": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()) if len(y) else np.nan,
           "rps": float(((cp - ct) ** 2)[:, :2].mean()) if len(y) else np.nan}
    for k, name in enumerate(("home", "draw", "away")):
        picked, real = pick == k, y == k
        out[f"picked_{name}"] = int(picked.sum())
        out[f"precision_{name}"] = float(real[picked].mean()) if picked.any() else np.nan
        out[f"recall_{name}"] = float(picked[real].mean()) if real.any() else np.nan
    return out


def confidence_table(P, y):
    rows = []
    for th in (0, .5, .6, .65, .7, .75, .8):
        m = P.max(1) >= th
        rows.append({"min_prob": th, "picks": int(m.sum()), "share": float(m.mean()),
                     "hit_rate": float((P[m].argmax(1) == y[m]).mean()) if m.any() else None,
                     "stated": float(P[m].max(1).mean()) if m.any() else None})
    return pd.DataFrame(rows)


def threshold_for(P, y, target, outcome=None, min_picks=30):
    """Lowest confidence cut-off reaching the target accuracy (or the precision of one outcome).
    Returns None when no cut-off with at least `min_picks` matches gets there."""
    pick, top = P.argmax(1), P.max(1)
    for th in np.arange(.33, .96, .01):
        m = top >= th
        if outcome is not None:
            m &= pick == outcome
        if m.sum() < min_picks:
            return None
        if (pick[m] == y[m]).mean() >= target:
            return {"threshold": float(round(th, 2)), "achieved": float((pick[m] == y[m]).mean()), "picks": int(m.sum())}
    return None


def calibration(P, y):
    p, t = P.ravel(), np.eye(3)[y].ravel()
    band = np.minimum((p * 10).astype(int), 9)
    return pd.DataFrame([{"Model said": f"{b * 10}-{b * 10 + 10}%", "Average said": p[band == b].mean(),
                          "Actually happened": t[band == b].mean(), "Cases": int((band == b).sum())}
                         for b in range(10) if (band == b).sum() >= 20])


def _binary_log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def goals_summary(oof) -> dict:
    """Per market: model vs the league's usual rate (and vs bookmaker odds for over 2.5)."""
    out = {}
    for name in ("over25", "btts"):
        y, p, base = (oof[c].to_numpy(float) for c in (f"y_{name}", f"p_{name}", f"base_{name}"))
        out[name] = {"matches": len(y), "happened": float(y.mean()),
                     "accuracy": float(((p >= .5) == y).mean()),
                     "usual_accuracy": float(((base >= .5) == y).mean()),
                     "log_loss": _binary_log_loss(p, y), "usual_log_loss": _binary_log_loss(base, y)}
        # one bad season must not be hidden by the others
        gains = [_binary_log_loss(g[f"base_{name}"].to_numpy(float), g[f"y_{name}"].to_numpy(float))
                 - _binary_log_loss(g[f"p_{name}"].to_numpy(float), g[f"y_{name}"].to_numpy(float))
                 for _, g in oof.groupby("season")]
        out[name]["seasons_better"] = int(sum(g > 0 for g in gains))
        out[name]["seasons"] = len(gains)
        out[name]["passes"] = out[name]["log_loss"] < out[name]["usual_log_loss"] - .002
        if name == "over25":
            m = np.isfinite(oof.book_over25.to_numpy(float))
            out[name]["book_log_loss"] = _binary_log_loss(oof.book_over25.to_numpy(float)[m], y[m])
            out[name]["model_log_loss_same_matches"] = _binary_log_loss(p[m], y[m])
    return out