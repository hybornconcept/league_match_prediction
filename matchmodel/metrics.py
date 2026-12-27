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
