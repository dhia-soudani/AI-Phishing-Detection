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
    st.markdown(ui.verdict_html(banner), unsafe_allow_html=True)


def render_model_tab(analysis) -> None:
    explanation = analysis.explanation
    if explanation is None:
        st.write(ui.no_explanation_text(analysis))
        return
    st.caption(ui.constant_text(explanation))
    scale = ui.explanation_scale(explanation)
    left, right = st.columns(2)
    with left:
        st.markdown(
            ui.terms_block_html('Pushes toward "suspicious"', explanation.top_suspicious, "suspicious", scale),
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            ui.terms_block_html('Pushes toward "legitimate"', explanation.top_legitimate, "legitimate", scale),
            unsafe_allow_html=True,
        )
    st.caption(
        "The weights are exact for the model's calculation, but a single word is not a rule: "
        "the model combines all words."
    )


def render_urls_tab(analysis) -> None:
    st.markdown(ui.summary_html(ui.url_summary(analysis.url_report)), unsafe_allow_html=True)
    for card in ui.url_cards(analysis.url_report):
        with st.expander(f"{card.title}: {card.severity_label}"):
            st.code(card.defanged_url, language=None)
            st.caption("Link made non-clickable (hxxp, [.]) for display.")
            st.markdown(ui.indicators_html(card), unsafe_allow_html=True)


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
        st.markdown(ui.notice_html(warning), unsafe_allow_html=True)

    first, second, third = st.columns(3)
    first.markdown(ui.score_card_html(analysis), unsafe_allow_html=True)
    second.markdown(ui.coverage_card_html(analysis), unsafe_allow_html=True)
    third.markdown(ui.links_card_html(analysis.url_report), unsafe_allow_html=True)

    tab_model, tab_urls, tab_limits = st.tabs(["Model", "Links", "Limits"])
    with tab_model:
        render_model_tab(analysis)
    with tab_urls:
        render_urls_tab(analysis)
    with tab_limits:
        st.markdown(ui.limits_html(analysis.limits), unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="AI Phishing Detection", layout="wide")
    st.markdown(f"<style>{ui.CSS}</style>", unsafe_allow_html=True)
    st.markdown(ui.hero_html("AI Phishing Detection: triage aid", ui.HEADER_CAPTION), unsafe_allow_html=True)
    st.markdown(ui.notice_html(ui.ENGLISH_NOTICE), unsafe_allow_html=True)

    with st.sidebar:
        st.header("Fictional examples")
        st.selectbox(
            "Load an example", [NO_EXAMPLE] + list(SAMPLES), key="example_choice", on_change=_load_example
        )
        st.markdown(ui.note_html(ui.PRIVACY_NOTE), unsafe_allow_html=True)

    st.session_state.setdefault("email_text", "")
    st.text_area("Paste the text of an email (subject and body)", key="email_text", height=260)
    text = st.session_state["email_text"]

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