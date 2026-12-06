"""Streamlit dashboard: thin display layer over `analyze_email`.

Run from the project root:
    streamlit run app/dashboard.py

No business logic here: everything comes from `src.predict`, and formatting from `app.components`.
Nothing is written to disk; no link is opened.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # project paths (models/, data/) are relative to the root

import streamlit as st  # noqa: E402

from app import components as ui  # noqa: E402
from src.predict import analyze_email, load_model  # noqa: E402
from src.synthetic_check import load_samples  # noqa: E402

NO_EXAMPLE = "(none)"

try:
    SAMPLES = {sample["id"]: sample for sample in load_samples()}
except (OSError, ValueError):
    SAMPLES = {}


@st.cache_resource
def get_model():
    return load_model()


def _load_example() -> None:
    sample = SAMPLES.get(st.session_state.get("example_choice", NO_EXAMPLE))
    if sample:
        st.session_state["email_text"] = f"{sample['subject']}\n\n{sample['body']}"


def _clear() -> None:
    st.session_state["email_text"] = ""
    st.session_state["example_choice"] = NO_EXAMPLE


def render_banner(banner: ui.Banner) -> None:
    box = st.warning if banner.kind == "warning" else st.info
    box(f"**{banner.title}**\n\n{banner.detail}")


def render_model_tab(analysis) -> None:
    explanation = analysis.explanation
    if explanation is None:
        st.write(ui.no_explanation_text(analysis))
        return
    st.caption(ui.constant_text(explanation))
    left, right = st.columns(2)
    with left:
        st.markdown("**Pushes toward \"suspicious\"**")
        st.table(ui.term_rows(explanation.top_suspicious))
    with right:
        st.markdown("**Pushes toward \"legitimate\"**")
        st.table(ui.term_rows(explanation.top_legitimate))
    st.caption(
        "The weights are exact for the model's calculation, but a single word is not a rule: "
        "the model combines all words."
    )


def render_urls_tab(analysis) -> None:
    st.write(ui.url_summary(analysis.url_report))
    for card in ui.url_cards(analysis.url_report):
        with st.expander(f"{card.title}: {card.severity_label}"):
            st.code(card.defanged_url, language=None)
            st.caption("Link made non-clickable (hxxp, [.]) for display.")
            if not card.indicators:
                st.write("No indicators on the shape of this link.")
            for item in card.indicators:
                st.markdown(f"**{item.id}** ({item.severity_label}): {item.reason}")
                st.caption(f"Limit: {item.caveat}")


def render_performance_section() -> None:
    st.subheader("Performance")
    st.caption(ui.PERFORMANCE_CAPTION)
    col_rand, col_loco = st.columns(2)
    col_rand.metric("Random split", ui.RANDOM_SPLIT_SCORE)
    col_loco.metric("Leave-one-corpus-out (3 folds)", ui.LEAVE_ONE_CORPUS_OUT_SCORES)
    st.table(ui.performance_rows())


def render_analysis(analysis) -> None:
    render_banner(ui.build_banner(analysis))
    for warning in analysis.warnings:
        st.warning(warning)

    first, second = st.columns(2)
    first.metric("Model score (not calibrated)", ui.score_text(analysis))
    second.metric("Vocabulary coverage", ui.coverage_text(analysis))

    tab_model, tab_urls, tab_limits = st.tabs(["Model", "Links", "Limits"])
    with tab_model:
        render_model_tab(analysis)
    with tab_urls:
        render_urls_tab(analysis)
    with tab_limits:
        for limit in analysis.limits:
            st.markdown(f"- {limit}")


def main() -> None:
    st.set_page_config(page_title="AI Phishing Detection", layout="wide")
    st.title("AI Phishing Detection: triage aid")
    st.caption(ui.HEADER_CAPTION)
    st.info(ui.ENGLISH_NOTICE)

    with st.sidebar:
        st.header("Fictional examples")
        st.selectbox(
            "Load an example", [NO_EXAMPLE] + list(SAMPLES), key="example_choice", on_change=_load_example
        )
        st.caption(ui.PRIVACY_NOTE)

    st.session_state.setdefault("email_text", "")
    text = st.text_area("Paste the text of an email (subject and body)", key="email_text", height=260)

    left, right = st.columns([1, 5])
    analyze = left.button("Analyze", type="primary")
    right.button("Clear", on_click=_clear)

    if analyze:
        try:
            model = get_model()
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        render_analysis(analyze_email(text, pipeline=model))

    render_performance_section()


main()
        render_analysis(analyze_email(text, pipeline=model))


main()
