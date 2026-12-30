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
    assert not at.dataframe or "match_id" not in at.dataframe[0].value.columns  # no stray raw tables
    next(s for s in at.slider if s.label == "Minimum confidence").set_value(0.7).run()
    next(s for s in at.slider if s.label == "Temperature").set_value(1.5).run()
    assert [tab.label for tab in at.tabs] == ["Match preview", "Goals markets", "Season track record", "AI chat", "Model track record"]
    for league in ("EPL", "L1"):
        at.selectbox(key="preview_league").select(league).run()
        at.selectbox(key="goals_league").select(league).run()
        assert not at.exception


def test_predict_button_and_played_match():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/serving/meta.parquet").exists():
        pytest.skip("run python -m matchmodel.daily first")
    preds, games = store.read("predictions"), store.read("matches")
    app = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=120).run()

    def choose(league, home, away):
        app.selectbox(key="preview_league").select(league).run()
        app.selectbox(key=f"preview_home_{league}").select(home).run()
        app.selectbox(key=f"preview_away_{league}").select(away).run()

    nxt = preds[preds.league == "EPL"].iloc[0]
    choose("EPL", nxt.home, nxt.away)
    assert any("Press **Predict match**" in i.value for i in app.info)
    next(b for b in app.button if b.label == "Predict match").click().run()
    assert not app.exception and not any("Press **Predict match**" in i.value for i in app.info)

    epl = games[games.league == "EPL"]
    done = epl[epl.season == epl.season.max()].iloc[-1]
    choose("EPL", done.home_team, done.away_team)
    assert not app.exception and "Predict match" not in [b.label for b in app.button]
    assert any("already been played" in w.value for w in app.warning)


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


def test_live_record_counts_only_predictions_saved_before_kickoff():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/tabs"))
    from tab_season import build_record

    kickoff = pd.Timestamp("2027-01-02 15:00", tz="UTC")
    games = pd.DataFrame([{"league": "EPL", "season": "2026-27", "home_team": h, "away_team": a,
                           "match_date": pd.Timestamp("2027-01-02"), "kickoff_utc": kickoff, "fthg": 2, "ftag": 0}
                          for h, a in (("Arsenal", "Chelsea"), ("Leeds", "Fulham"))])

    def entry(home, away, when, p_home):
        return {"league": "EPL", "home": home, "away": away, "home_win_pct": p_home, "draw_pct": 20.0,
                "away_win_pct": 80 - p_home, "match_date": pd.Timestamp("2027-01-02"), "kickoff_utc": kickoff,
                "predicted_at": pd.Timestamp(when, tz="UTC")}

    log = pd.DataFrame([entry("Arsenal", "Chelsea", "2027-01-01 05:00", 50.0),
                        entry("Arsenal", "Chelsea", "2027-01-02 05:00", 60.0),
                        entry("Arsenal", "Chelsea", "2027-01-02 18:00", 10.0),   # after kickoff
                        entry("Leeds", "Fulham", "2027-01-02 16:00", 70.0)])     # after kickoff only
    record = build_record(log, games)
    assert len(record) == 1 and record.Confidence.item() == 60 and record.Result.item() == ["Correct"]
    assert record.Trend.item() == [50.0, 60.0]
    assert build_record(pd.DataFrame(), games).empty


def test_log_is_appended_locally(tmp_path, monkeypatch):
    monkeypatch.delenv("GCP_PROJECT", raising=False)
    assert store.read("predictions_log", root=tmp_path).empty
    for _ in range(2):
        store.write({}, log=pd.DataFrame({"a": [1]}), root=tmp_path)
    assert len(store.read("predictions_log", root=tmp_path)) == 2


def test_season_matches_without_a_saved_prediction_use_the_labelled_back_test():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/tabs"))
    from tab_season import BACKTEST, build_record

    games = store.read("matches") if (store.ROOT / "data/serving/matches.parquet").exists() else None
    if games is None:
        pytest.skip("run python -m matchmodel.daily first")
    oof = store.read("oof")
    record = build_record(pd.DataFrame(), games, oof)
    season = games[games.season == games.season.max()]
    assert len(record) == season.match_id.isin(oof.match_id).sum() > 0
    assert set(record.Source.str[0]) == {BACKTEST} and record["Predicted on"].isna().all()


def app_module(name):
    import importlib
    import sys
    from pathlib import Path
    app = Path(__file__).resolve().parents[1] / "app"
    sys.path[:0] = [str(app), str(app / "tabs")]
    return importlib.import_module(name)


def test_goals_probabilities_match_a_direct_calculation():
    from scipy.stats import poisson
    from matchmodel.markets import grid_probabilities
    over, both = grid_probabilities(np.array([1.6]), np.array([1.1]), 0.0)
    np.testing.assert_allclose(over, 1 - poisson.cdf(2, 2.7), atol=1e-4)
    np.testing.assert_allclose(both, (1 - np.exp(-1.6)) * (1 - np.exp(-1.1)), atol=1e-4)


@pytest.fixture(scope="module")
def chat_tools():
    if not (store.ROOT / "data/serving/markets.parquet").exists():
        pytest.skip("run python -m matchmodel.daily first")
    names = ("matches", "predictions", "markets", "oof", "predictions_log")
    return app_module("tab_chat").Tools({n: store.read(n) for n in names}, today=pd.Timestamp("2026-12-29"))


def test_chat_tools_return_the_table_numbers(chat_tools):
    import json
    row = store.read("predictions").iloc[0]
    out = json.loads(chat_tools.run("match_prediction", {"home": row.home.lower(), "away": row.away})[0])
    assert out["home_win_pct"] == row.home_win_pct and "over_2_5_goals_pct" in out
    assert chat_tools.run("team_form", {"team": "Nowhere Rovers"})[1]
    assert chat_tools.run("delete_everything", {})[1]
    assert json.loads(chat_tools.run("track_record", {})[0])["season_matches"] > 0


def fake_groq(*turns):
    """Returns (post function, list of request messages). A turn is a reply message or an exception to raise."""
    sent = []

    class Reply:
        def __init__(self, message): self.message = message
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": self.message}]}

    def post(url, **kwargs):
        sent.append(list(kwargs["json"]["messages"]))
        turn = turns[len(sent) - 1]
        if isinstance(turn, Exception):
            raise turn
        return Reply(turn)

    return post, sent


def tool_call(name, arguments):
    import json
    return {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                                 "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_chat_runs_a_tool_then_answers(chat_tools):
    post, sent = fake_groq(tool_call("team_form", {"team": "Arsenal", "matches": None}), {"content": "done"})
    answer, used = app_module("tab_chat").ask([{"role": "user", "content": "form?"}], chat_tools, "key", post=post)
    assert answer == "done" and used == ["team_form"]
    assert sent[1][-2]["tool_calls"][0]["id"] == sent[1][-1]["tool_call_id"] == "c1"
    assert sent[1][-1]["role"] == "tool" and "Arsenal" in sent[1][-1]["content"]


def test_chat_rejects_percentages_that_are_not_in_the_data(chat_tools):
    chat = app_module("tab_chat")
    question = [{"role": "user", "content": "Augsburg v Dortmund?"}]
    row = store.read("predictions").iloc[0]
    call = tool_call("match_prediction", {"home": row.home, "away": row.away})
    good = {"content": f"Home win {row.home_win_pct}%."}
    post, sent = fake_groq(call, {"content": "Home win 99%."}, good)
    assert chat.ask(question, chat_tools, "key", post=post)[0] == good["content"]
    assert "did not come from any tool result" in sent[2][-1]["content"]
    post, _ = fake_groq({"content": "Certainly 99%."}, {"content": "Still 99%."})
    assert chat.ask(question, chat_tools, "key", post=post)[0] == chat.SORRY


def test_chat_retries_once_after_a_timeout(chat_tools):
    import requests
    post, sent = fake_groq(requests.ReadTimeout("slow"), {"content": "hello"})
    assert app_module("tab_chat").ask([{"role": "user", "content": "hi"}], chat_tools, "key", post=post)[0] == "hello"
    assert len(sent) == 2


def test_chat_error_shows_the_status_and_reason():
    import requests

    class Response:
        status_code = 422
        def json(self): return {"error": {"message": "bad field"}}

    text = app_module("tab_chat").error_message(requests.HTTPError(response=Response()))
    assert "422" in text and "bad field" in text


def test_league_table_adds_up(chat_tools):
    out = chat_tools.league_table("Premier League")["table"]
    assert all(r["played"] == r["won"] + r["drawn"] + r["lost"] for r in out)
    assert sum(r["for"] for r in out) == sum(r["against"] for r in out)
    assert [r["points"] for r in out] == sorted((r["points"] for r in out), reverse=True)


def test_app_does_not_need_training_libraries():
    """Streamlit Cloud installs app/requirements.txt only, which has no torch, lightgbm, scikit-learn or scipy."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = ("import sys; sys.modules.update(dict.fromkeys(['torch','lightgbm','sklearn','scipy','joblib']));"
            f"sys.path[:0]=[{str(root)!r}, {str(root / 'app')!r}, {str(root / 'app' / 'tabs')!r}];"
            "import tab_preview, tab_goals, tab_season, tab_chat, tab_model")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_chat_tab_shows_a_message_when_the_service_is_unreachable(monkeypatch):
    from pathlib import Path
    import requests
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    if not (root / "data/serving/markets.parquet").exists():
        pytest.skip("run python -m matchmodel.daily first")

    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr(requests, "post", offline)
    monkeypatch.setattr(app_module("tab_chat").ask, "__defaults__", ("openai/gpt-oss-120b", offline))
    at = AppTest.from_file(str(root / "app/streamlit_app.py"), default_timeout=120).run()
    at.text_input(key="chat_text").input("hello")
    at.button(key="chat_send").click().run()
    assert not at.exception and any("could not be reached" in e.value for e in at.error)