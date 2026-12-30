"""Run with:  streamlit run app/streamlit_app.py

One file per tab in app/tabs. Shared code is in app/common.py and app/utils.py.
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "app"), str(ROOT / "app" / "tabs")]

import tab_chat  # noqa: E402
import tab_goals  # noqa: E402
import tab_model  # noqa: E402
import tab_preview  # noqa: E402
import tab_season  # noqa: E402
from common import disclaimer, table  # noqa: E402
from utils import APP_STYLES  # noqa: E402

st.set_page_config(page_title="Football match centre", page_icon=":material/sports_soccer:", layout="wide")
st.html(APP_STYLES)
st.title("TOP 5 european football leagues Match Prediction")
st.caption("Explore club form, historical meetings and home-win / draw / away-win estimates.")

try:
    for name in ("meta", "matches", "predictions"):
        table(name)
except Exception as exc:  # show the reason instead of a traceback
    st.error(f"No data yet. Run `python -m matchmodel.daily` first. ({escape(type(exc).__name__)}: {escape(str(exc))})")
    st.stop()

TABS = (("Match preview", tab_preview), ("Goals markets", tab_goals), ("Season track record", tab_season),
        ("AI chat", tab_chat), ("Model track record", tab_model))
for tab, (_, module) in zip(st.tabs([name for name, _ in TABS]), TABS):
    with tab:
        module.render()
        if module is not tab_chat:  # the chat tab shows it under its input box
            st.caption(disclaimer())