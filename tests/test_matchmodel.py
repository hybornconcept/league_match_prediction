import numpy as np
import pandas as pd
import pytest
from matchmodel.features import build, devig
from matchmodel.models import blend
from matchmodel.predict import predict, percentages, season_of, find_team, DATA, MODEL


@pytest.fixture(scope="module")
def raw():
    return pd.read_parquet(DATA)


def test_future_results_cannot_change_past_features(raw):
    cut = pd.Timestamp("2024-01-01")
    changed = raw.copy()
    later = changed.match_date >= cut
    changed.loc[later, ["fthg", "ftag"]] = 9
    changed.loc[later, "ftr"] = "D"
    a, Fa, Sa = build(raw)
    _, Fb, Sb = build(changed)
    upto = (a.match_date <= cut).to_numpy()          # includes same-day matches
    pd.testing.assert_frame_equal(Fa[upto], Fb[upto])
    np.testing.assert_array_equal(Sa[upto], Sb[upto])


def test_training_and_serving_features_match(raw):
    day = raw.match_date[raw.season == "2025-26"].sort_values().iloc[500]
    full, F, S = build(raw)
    partial = raw[raw.match_date <= day].copy()
    partial.loc[partial.match_date == day, ["ftr", "fthg", "ftag"]] = [None, pd.NA, pd.NA]
    p, Fp, Sp = build(partial)
    i, j = np.flatnonzero(full.match_date == day), np.flatnonzero(p.match_date == day)
    np.testing.assert_allclose(F.iloc[i].to_numpy(), Fp.iloc[j].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(S[i], Sp[j])


@pytest.mark.parametrize("p", [[1 / 3] * 3, [.5, .25, .25], [.9994, .0003, .0003], [.335, .3325, .3325]])
def test_percentages_total_exactly_100(p):
    assert sum(round(x * 10) for x in percentages(p)) == 1000


def test_percentages_random():
    for p in np.random.default_rng(0).dirichlet([1, 1, 1], 2000):
        assert sum(round(x * 10) for x in percentages(p)) == 1000


def test_devig_and_bad_odds():
    assert sum(devig(2.0, 3.5, 4.0)) == pytest.approx(1)
    assert np.isnan(devig(0, 3, 4)[0]) and np.isnan(devig(np.nan, 3, 4)[0])


def test_blend_rows_sum_to_one():
    a = np.random.default_rng(1).dirichlet([1, 1, 1], 20)
    np.testing.assert_allclose(blend([a, a[::-1]], [.3, .7, .9]).sum(1), 1)


def test_season_boundary():
    assert season_of(pd.Timestamp("2027-01-05")) == "2026-27"
    assert season_of(pd.Timestamp("2027-08-05")) == "2027-28"


def test_team_suggestion():
    with pytest.raises(ValueError, match="Arsenal"):
        find_team("Arsnal", ["Arsenal", "Chelsea"])


@pytest.mark.skipif(not MODEL.exists(), reason="run python -m matchmodel.train first")
def test_end_to_end():
    fx = [{"home": "Barcelona", "away": "Real Madrid", "date": "2027-01-10"},
          {"home": "Arsenal", "away": "Chelsea", "date": "2027-01-03", "odds_h": 1.9, "odds_d": 3.6, "odds_a": 4.1}]
    r = predict(fx)
    assert list(r.model) == ["stats only", "with odds"]
    for _, x in r.iterrows():
        assert x["home_win_%"] + x["draw_%"] + x["away_win_%"] == pytest.approx(100, abs=1e-9)
    pd.testing.assert_frame_equal(r, predict(fx))


@pytest.mark.parametrize("bad", [
    {"home": "Barcelona", "away": "Arsenal", "date": "2027-01-10"},
    {"home": "Barcelona", "away": "Barcelona", "date": "2027-01-10"},
    {"home": "Barcelona", "away": "Real Madrid", "date": "2024-01-10"}])
@pytest.mark.skipif(not MODEL.exists(), reason="run python -m matchmodel.train first")
def test_rejects_invalid_fixtures(bad):
    with pytest.raises(ValueError):
        predict([bad])
