"""Tab 5: how the model did on past seasons it had not seen."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from common import table
from matchmodel import metrics


def record_tab(oof: pd.DataFrame) -> None:
    st.caption("How the model did on past matches it had NOT seen. The sliders explore those results; "
               "they do not change the live predictions.")
    with st.expander("What do these words mean?", expanded=False):
        st.markdown(
            "- **Accuracy**: out of the matches kept, how often the pick was right.\n"
            "- **Precision**: when the model picked a home win (or draw, or away win), how often it was right.\n"
            "- **Recall**: of all real home wins (or draws, or away wins), how many the model picked.\n"
            "- **Minimum confidence**: only keep matches where the top probability is at least this.\n"
            "- **Temperature**: below 1 makes probabilities bolder, above 1 more cautious. 1 is what the model says.\n"
            "- **Log loss**: how wrong the probabilities are. Lower is better.\n\n"
            "Accuracy and precision are **results**, so you cannot set them directly. You set a target and "
            "the page finds how confident the model must be to have reached it.")
    variant = st.radio("Model", ["stats", "market"], horizontal=True,
                       format_func={"stats": "Statistics only", "market": "With pre-match odds"}.get)
    data = oof[oof.variant == variant]
    y = data.y.to_numpy(int)
    a, b = st.columns(2)
    temperature = a.slider("Temperature", 0.5, 2.0, 1.0, 0.05)
    minimum = b.slider("Minimum confidence", 0.0, 0.85, 0.0, 0.01)
    P = metrics.apply_temperature(data[["p_h", "p_d", "p_a"]].to_numpy(float), temperature)
    keep = P.max(1) >= minimum
    if not keep.any():
        st.warning("No match is that confident. Lower the slider.")
        return
    s = metrics.scores(P[keep], y[keep])
    for column, (label, value) in zip(st.columns(4), (
            ("Matches kept", f"{s['matches']:,} ({keep.mean():.0%})"), ("Accuracy", f"{s['accuracy']:.1%}"),
            ("Log loss", f"{s['log_loss']:.3f}"), ("Ranked probability score", f"{s['rps']:.3f}"))):
        column.metric(label, value, border=True)
    st.dataframe(pd.DataFrame([{
        "Outcome": name, "Times picked": s[f"picked_{k}"], "Precision": s[f"precision_{k}"],
        "Recall": s[f"recall_{k}"]} for name, k in zip(metrics.OUTCOMES, ("home", "draw", "away"))]),
        hide_index=True, column_config={c: st.column_config.NumberColumn(format="percent")
                                        for c in ("Precision", "Recall")})

    st.markdown("#### Set a target")
    a, b, c = st.columns(3)
    target_acc = a.slider("Target accuracy", 0.50, 0.90, 0.75, 0.01)
    target_prec = b.slider("Target precision", 0.50, 0.90, 0.70, 0.01)
    outcome = c.selectbox("Precision of", range(3), format_func=metrics.OUTCOMES.__getitem__)
    for label, target, which in (("accuracy", target_acc, None),
                                 (f"{metrics.OUTCOMES[outcome].lower()} precision", target_prec, outcome)):
        found = metrics.threshold_for(P, y, target, which)
        if found:
            st.success(f"For {target:.0%} {label}: keep confidence of at least {found['threshold']:.0%}. "
                       f"That is {found['picks']:,} past picks, {found['achieved']:.1%} achieved.")
        else:
            st.error(f"No confidence level with 30 or more past matches reaches {target:.0%} {label}.")
    st.caption("Past performance of a chosen cut-off tends to look a little better than future performance.")
    st.markdown("#### Is the model honest about its confidence?")
    st.dataframe(metrics.calibration(P, y), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ("Average said", "Actually happened")})


def render() -> None:
    record_tab(table("oof"))