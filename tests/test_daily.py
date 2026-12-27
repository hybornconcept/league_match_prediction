"""Offline tests of the daily pipeline, with a fake ESPN and fake fixtures file."""
import numpy as np
import pandas as pd
import pytest
from matchmodel import metrics, schedule, store
from matchmodel.predict import DATA, MODEL, predict
from matchmodel.serve import build_tables


@pytest.fixture(scope="module")
def matches():
    return pd.read_parquet(DATA)


def event(home, away, when, score=None, venue="Test Ground"):
    status = {"completed": score is not None, "name": "STATUS_FULL_TIME" if score else "STATUS_SCHEDULED"}
    sides = [{"homeAway": s, "team": {"displayName": n}, "score": str(score[i]) if score else "0"}
             for i, (s, n) in enumerate((("home", home), ("away", away)))]
    return {"date": when, "status": {"type": status},
            "competitions": [{"venue": {"fullName": venue}, "competitors": sides}]}


def test_parse_events_reads_venue_score_and_skips_junk():
    payload = {"events": [event("A", "B", "2026-12-26T15:00Z", (2, 1)), {"date": "broken"}]}
    rows = schedule.parse_events(payload, "EPL")
    assert len(rows) == 1 and rows[0]["venue"] == "Test Ground" and rows[0]["fthg"] == 2


def test_name_mapping(matches):
    events = pd.DataFrame(schedule.parse_events({"events": [
        event("Manchester City", "Wolverhampton Wanderers", "2027-01-02T15:00Z"),
        event("AFC Bournemouth", "Brighton & Hove Albion", "2027-01-02T15:00Z")]}, "EPL"))
    found = {n: v for (_, n), v in schedule.map_names(events, matches).items()}
    assert found == {"Manchester City": "Man City", "Wolverhampton Wanderers": "Wolves",
                     "AFC Bournemouth": "Bournemouth", "Brighton & Hove Albion": "Brighton"}


def test_upcoming_and_played(matches):
    last = matches.match_date.max()
    day = last + pd.Timedelta(days=6)
    events = pd.DataFrame(schedule.parse_events({"events": [
        event("Arsenal", "Chelsea", f"{day:%Y-%m-%d}T15:00Z", venue="Emirates Stadium")]}, "EPL"))
    events["home_team"], events["away_team"] = events.espn_home, events.espn_away
    odds = schedule.fetch_odds(get=lambda *a, **k: (_ for _ in ()).throw(ValueError("offline")))
    results, preds = build_tables(matches, events, odds, MODEL, today=last)
    game = preds[(preds.home == "Arsenal") & (preds.away == "Chelsea")]
    if len(game):   # not yet played this season
        assert game.scheduled.item() and game.venue.item() == "Emirates Stadium"
    total = preds[["home_win_pct", "draw_pct", "away_win_pct"]].sum(axis=1)
    np.testing.assert_allclose(total, 100)
    season = results.season.max()
    played = set(map(tuple, results[results.season == season][["home_team", "away_team"]].to_numpy()))
    assert not played & set(map(tuple, preds[["home", "away"]].to_numpy()))


def test_new_club_is_allowed_when_league_is_given(matches):
    day = matches.match_date.max() + pd.Timedelta(days=5)
    out = predict([{"home": "Brand New FC", "away": "Arsenal", "league": "EPL", "date": day}], data=matches)
    assert len(out) == 1


def test_metrics():
    rng = np.random.default_rng(0)
    P = rng.dirichlet([4, 2, 3], 500)
    y = np.array([rng.choice(3, p=p) for p in P])
    np.testing.assert_allclose(metrics.apply_temperature(P, 1.0), P)
    assert metrics.apply_temperature(P, .5).max(1).mean() > P.max(1).mean()
    assert metrics.threshold_for(P, y, 1.01) is None
    assert 0 <= metrics.scores(P, y)["accuracy"] <= 1


def test_store_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv("GCP_PROJECT", raising=False)
    store.write({"meta": pd.DataFrame({"a": [1]})}, root=tmp_path)
    assert store.read("meta", root=tmp_path).a.item() == 1
    with pytest.raises(ValueError):
        store.read("anything; drop table", root=tmp_path)


def test_app_renders_and_sliders_work():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/serving/meta.parquet").exists():
        pytest.skip("run python -m matchmodel.daily first")
    at = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=120).run()
    assert not at.exception and not at.error
    next(s for s in at.slider if s.label == "Minimum confidence").set_value(0.7).run()
    next(s for s in at.slider if s.label == "Temperature").set_value(1.5).run()
    for league in ("EPL", "L1"):
        at.selectbox[0].select(league).run()
        assert not at.exception


def test_update_fetches_only_the_current_season_and_adds_new_matches(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from footy import config, update as up

    full = pd.read_parquet(DATA)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data/raw")
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(config, "MATCHES_PATH", tmp_path / "matches.parquet")
    monkeypatch.setattr(config, "REQUEST_DELAY_SECONDS", 0)
    monkeypatch.setattr(config, "CURRENT_SEASON", "2627")
    cut = full.match_date.max() - pd.Timedelta(days=10)
    full[full.match_date <= cut].to_parquet(config.MATCHES_PATH, index=False)
    fetched = []

    def fake_download(season, div, force=False):       # writes what football-data would now serve
        fetched.append((season, div))
        rows = full[(full.season_code == season) & (full["div"] == div)]
        raw = pd.DataFrame({"Div": div, "Date": rows.match_date.dt.strftime("%d/%m/%Y"),
                            "HomeTeam": rows.home_team, "AwayTeam": rows.away_team,
                            "FTHG": rows.fthg, "FTAG": rows.ftag, "FTR": rows.ftr, "Time": "15:00"})
        path = up.raw_path(season, div)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path, index=False)

    monkeypatch.setattr(up, "download_one", fake_download)
    out = up.update()
    assert sorted(fetched) == sorted(("2627", d) for d in config.LEAGUES)
    assert len(out) == len(full) and set(out.match_id) == set(full.match_id)
    old = out.season_code != "2627"
    pd.testing.assert_frame_equal(out[old].reset_index(drop=True),
                                  full[full.season_code != "2627"].reset_index(drop=True), check_dtype=False)


def test_espn_starts_near_the_latest_result_not_the_first_season(matches):
    from datetime import date
    last = matches.match_date.max().date()
    today = last + pd.Timedelta(days=6).to_pytimedelta()
    assert schedule.fetch_start(matches, True, today=today) == last - pd.Timedelta(days=7).to_pytimedelta()
    assert schedule.fetch_start(matches, False, today=today) == date(2026, 8, 1)
    assert schedule.fetch_start(matches, True, backfill=True, today=today) == date(2020, 8, 1)


def test_events_are_stored_and_newer_copy_wins(matches, tmp_path):
    class Reply:
        def __init__(self, score): self.score = score
        def raise_for_status(self): pass
        def json(self):
            return {"events": [event("Arsenal", "Chelsea", "2027-01-02T15:00Z", self.score) | {"id": "1"}]}

    for score in (None, (2, 0)):
        out = schedule.update_events(matches, root=tmp_path, get=lambda *a, **k: Reply(score))
    assert len(out) == 1 and out.completed.item() and out.fthg.item() == 2
