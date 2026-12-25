"""Leakage-safe features. ONE code path for history and for upcoming fixtures.

Matches are processed one date at a time: every match on a date is described from
the state *before* that date, and only afterwards are results fed into the state.
Fixtures without a result (ftr missing) get features and never update anything.
"""
from collections import deque
import numpy as np
import pandas as pd

SEQ_LEN = 10
FORM = ["pts", "gf", "ga", "sf", "sa", "stf", "sta", "cf", "ca"]
SEQ_DIM = len(FORM) + 3  # + is_home, opponent Elo, days since that match
LEAGUES = ["BL", "EPL", "L1", "LL", "SA"]


class Team:
    def __init__(self):
        self.elo = self.elo_gd = 1450.0
        self.pi_h = self.pi_a = 0.0                  # pi-ratings (Constantinou & Fenton)
        self.att = self.dfn = 0.0                    # goal-based attack / defence (log scale)
        self.satt = self.sdfn = 0.0                  # same, from shots on target (chance quality proxy)
        self.fast, self.slow, self.venue = {}, {}, {"H": {}, "A": {}}
        self.seq = deque(maxlen=SEQ_LEN)
        self.last = None
        self.season, self.played = None, 0

    def new_season(self, season):
        if self.season is not None and self.season != season:
            self.elo = 1500 + .80 * (self.elo - 1500)
            self.elo_gd = 1500 + .80 * (self.elo_gd - 1500)
            for k in ("pi_h", "pi_a", "att", "dfn", "satt", "sdfn"):
                setattr(self, k, getattr(self, k) * .85)
            self.played = 0
        self.season = season


def _ewm(store, values, alpha):
    for k, v in values.items():
        if not np.isnan(v):
            store[k] = v if k not in store else store[k] + alpha * (v - store[k])


def devig(h, d, a):
    """Decimal odds -> probabilities with the bookmaker margin removed."""
    if not all(np.isfinite([h, d, a])) or min(h, d, a) <= 1:
        return np.nan, np.nan, np.nan
    inv = np.array([1 / h, 1 / d, 1 / a])
    return tuple(inv / inv.sum())


def _num(x):
    return np.nan if x is None or pd.isna(x) else float(x)


def build(df):
    """Return (features DataFrame, sequences [n, 2, SEQ_LEN, SEQ_DIM]) aligned to the sorted df."""
    df = df.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    teams, rows = {}, []
    seqs = np.zeros((len(df), 2, SEQ_LEN, SEQ_DIM), dtype=np.float32)
    lg_goals = {l: {"H": 1.5, "A": 1.2, "sH": 4.8, "sA": 4.0} for l in LEAGUES}
    records = df.to_dict("records")

    for date, idx in df.groupby("match_date", sort=True).indices.items():
        for i in idx:                                                    # 1) describe
            r = records[i]
            h = teams.setdefault(r["home_team_id"], Team())
            a = teams.setdefault(r["away_team_id"], Team())
            h.new_season(r["season"]); a.new_season(r["season"])
            lg = lg_goals[r["league"]]
            xh = lg["H"] * np.exp(h.att + a.dfn); xa = lg["A"] * np.exp(a.att + h.dfn)
            sxh = lg["sH"] * np.exp(h.satt + a.sdfn); sxa = lg["sA"] * np.exp(a.satt + h.sdfn)
            rest = [min((date - t.last).days, 14) if t.last is not None else np.nan for t in (h, a)]
            f = {
                "elo_diff": h.elo + 60 - a.elo, "elo_h": h.elo, "elo_a": a.elo,
                "elogd_diff": h.elo_gd + 60 - a.elo_gd,
                "pi_diff": h.pi_h - a.pi_a, "pi_h": h.pi_h, "pi_a": a.pi_a,
                "xg_h": xh, "xg_a": xa, "xg_diff": xh - xa, "xg_sum": xh + xa,
                "sot_h": sxh, "sot_a": sxa, "sot_diff": sxh - sxa,
                "rest_h": rest[0], "rest_a": rest[1], "rest_diff": rest[0] - rest[1],
                "played": min(h.played, a.played),
            }
            for name, sh, sa in (("fast", h.fast, a.fast), ("slow", h.slow, a.slow),
                                 ("venue", h.venue["H"], a.venue["A"])):
                for k in FORM:
                    f[f"{name}_{k}"] = sh.get(k, np.nan) - sa.get(k, np.nan)
            for l in LEAGUES:
                f[f"lg_{l}"] = float(r["league"] == l)
            # opening (pre-closing) average odds: available before kickoff
            o = devig(*(_num(r.get(f"odds_avg_{x}")) for x in "hda"))
            f["mk_h"], f["mk_d"], f["mk_a"] = o
            ov, un = _num(r.get("odds_avg_over25")), _num(r.get("odds_avg_under25"))
            f["mk_over"] = (1 / ov) / (1 / ov + 1 / un) if ov > 1 and un > 1 else np.nan
            rows.append(f)
            for side, t in enumerate((h, a)):
                if t.seq:
                    block = np.array([v[:-1] + [min((date - v[-1]).days, 60) / 30] for v in t.seq], np.float32)
                    seqs[i, side, -len(block):] = block

        for i in idx:                                                    # 2) learn
            r = records[i]
            if r.get("ftr") not in ("H", "D", "A"):
                continue
            h, a = teams[r["home_team_id"]], teams[r["away_team_id"]]
            lg = lg_goals[r["league"]]
            hg, ag = float(r["fthg"]), float(r["ftag"])
            gd = hg - ag
            score = 1.0 if gd > 0 else .5 if gd == 0 else 0.0
            h_elo_before, a_elo_before = h.elo, a.elo
            exp = 1 / (1 + 10 ** (-(h.elo + 60 - a.elo) / 400))
            d = 20 * (score - exp); h.elo += d; a.elo -= d
            exp = 1 / (1 + 10 ** (-(h.elo_gd + 60 - a.elo_gd) / 400))
            d = 16 * (np.log1p(abs(gd)) + 1) * (score - exp); h.elo_gd += d; a.elo_gd -= d
            # pi-ratings
            eh = np.sign(h.pi_h) * (10 ** (abs(h.pi_h) / 3) - 1)
            ea = np.sign(a.pi_a) * (10 ** (abs(a.pi_a) / 3) - 1)
            err = gd - (eh - ea)
            step = .06 * np.sign(err) * 3 * np.log10(1 + abs(err))
            h.pi_h += step; h.pi_a += .5 * step; a.pi_a -= step; a.pi_h -= .5 * step
            # attack / defence: gradient step on a Poisson likelihood
            xh = lg["H"] * np.exp(h.att + a.dfn); xa = lg["A"] * np.exp(a.att + h.dfn)
            h.att += .045 * (hg - xh); a.dfn += .045 * (hg - xh)
            a.att += .045 * (ag - xa); h.dfn += .045 * (ag - xa)
            hst, ast = _num(r.get("home_sot")), _num(r.get("away_sot"))
            if not np.isnan(hst + ast):
                sxh = lg["sH"] * np.exp(h.satt + a.sdfn); sxa = lg["sA"] * np.exp(a.satt + h.sdfn)
                h.satt += .012 * (hst - sxh); a.sdfn += .012 * (hst - sxh)
                a.satt += .012 * (ast - sxa); h.sdfn += .012 * (ast - sxa)
                lg["sH"] += .005 * (hst - lg["sH"]); lg["sA"] += .005 * (ast - lg["sA"])
            lg["H"] += .005 * (hg - lg["H"]); lg["A"] += .005 * (ag - lg["A"])
            # form and sequences
            for t, me, op, venue, gf, ga, opp_elo in ((h, "home", "away", "H", hg, ag, a_elo_before),
                                                      (a, "away", "home", "A", ag, hg, h_elo_before)):
                v = {"pts": 3. if gf > ga else 1. if gf == ga else 0., "gf": gf, "ga": ga,
                     "sf": _num(r.get(f"{me}_shots")), "sa": _num(r.get(f"{op}_shots")),
                     "stf": _num(r.get(f"{me}_sot")), "sta": _num(r.get(f"{op}_sot")),
                     "cf": _num(r.get(f"{me}_corners")), "ca": _num(r.get(f"{op}_corners"))}
                _ewm(t.fast, v, .25); _ewm(t.slow, v, .08); _ewm(t.venue[venue], v, .15)
                scale = [3, 3, 3, 15, 15, 6, 6, 8, 8]
                t.seq.append([0. if np.isnan(v[k]) else v[k] / s for k, s in zip(FORM, scale)]
                             + [float(venue == "H"), (opp_elo - 1500) / 200, date])
                t.last, t.played = date, t.played + 1
    return df, pd.DataFrame(rows), seqs


MARKET = ["mk_h", "mk_d", "mk_a", "mk_over"]
