"""Streamlit dashboard: thin display layer over `analyze_email`.

Run from the project root:
    streamlit run app/dashboard.py

No business logic here: everything comes from `src.predict`, and formatting from `app.components`.
Nothing is written to disk; no link is opened.
"""
import os
import sys
from datetime import datetime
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
NAV_ITEMS = ["Dashboard", "Phishing Detection", "Best Practices", "Analytics"]
STATUS_PILL = "Local analysis, nothing sent"

try:
    SAMPLES = {sample["id"]: sample for sample in load_samples()}
except (OSError, ValueError):
    SAMPLES = {}


@st.cache_resource
def get_model():
    return load_model()


# --- Callbacks (run before the script reruns, so they may set widget values) -------------


def _load_example() -> None:
    sample = SAMPLES.get(st.session_state.get("example_choice", NO_EXAMPLE))
    if sample:
        st.session_state["email_text"] = f"{sample['subject']}\n\n{sample['body']}"[: ui.MAX_EMAIL_CHARS]


def _clear() -> None:
    st.session_state["email_text"] = ""
    st.session_state["example_choice"] = NO_EXAMPLE
    st.session_state["last_analysis"] = None


def _pick_example(sample_id: str) -> None:
    sample = SAMPLES.get(sample_id)
    if sample:
        st.session_state["example_choice"] = sample_id
        st.session_state["email_text"] = f"{sample['subject']}\n\n{sample['body']}"[: ui.MAX_EMAIL_CHARS]
        st.session_state["active_section"] = "Phishing Detection"


def _apply_split() -> None:
    subject = st.session_state.get("split_subject", "")
    body = st.session_state.get("split_body", "")
    st.session_state["email_text"] = f"{subject}\n\n{body}".strip()[: ui.MAX_EMAIL_CHARS]


def _load_upload() -> None:
    uploaded = st.session_state.get("upload_file")
    if uploaded is not None:
        text = uploaded.getvalue().decode("utf-8", errors="replace")
        st.session_state["email_text"] = text[: ui.MAX_EMAIL_CHARS]


# --- Renderers ---------------------------------------------------------------------------


def render_search(query: str) -> None:
    """Results of the top search box: matching tips and loadable sample emails."""
    query = query.strip()
    if not query:
        return
    tips = ui.search_tips(query)
    sample_ids = ui.search_samples(query, SAMPLES)
    if not tips and not sample_ids:
        st.markdown(ui.notice_html(f"No tip or example matches \"{query}\"."), unsafe_allow_html=True)
        return
    st.markdown(ui.tip_hits_html(tips), unsafe_allow_html=True)
    if sample_ids:
        st.markdown('<div class="sm-search-title">Examples</div>', unsafe_allow_html=True)
        for sample_id in sample_ids:
            subject = SAMPLES[sample_id].get("subject", "")
            st.button(
                f"Load {sample_id}: {subject}",
                key=f"pick_{sample_id}",
                on_click=_pick_example,
                args=(sample_id,),
            )
    st.divider()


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
            st.caption(card.assessment)
            st.code(card.defanged_url, language=None)
            st.caption("Link made non-clickable (hxxp, [.]) for display.")
            st.markdown(ui.indicators_html(card), unsafe_allow_html=True)


def render_education_section() -> None:
    st.subheader("Phishing vs. Spam & Best Practices")
    st.caption("Context on spam versus targeted phishing and habits to double-check messages.")
    st.markdown(ui.educational_guide_html(), unsafe_allow_html=True)


def render_performance_section() -> None:
    st.subheader("Performance")
    st.caption(ui.PERFORMANCE_CAPTION)
    col_rand, col_loco = st.columns(2)
    col_rand.metric("Random split", ui.RANDOM_SPLIT_SCORE)
    col_loco.metric("Leave-one-corpus-out (3 folds)", ui.LEAVE_ONE_CORPUS_OUT_SCORES)
    st.table(ui.performance_rows())


def render_analysis(analysis) -> None:
    st.subheader("Analysis details")
    render_banner(ui.build_banner(analysis))
    for warning in analysis.warnings:
        st.markdown(ui.notice_html(warning), unsafe_allow_html=True)

    first, second, third = st.columns(3)
    first.markdown(ui.score_card_html(analysis), unsafe_allow_html=True)
    second.markdown(ui.coverage_card_html(analysis), unsafe_allow_html=True)
    third.markdown(ui.links_card_html(analysis.url_report), unsafe_allow_html=True)

    tab_model, tab_urls, tab_web, tab_limits, tab_guide = st.tabs(
        ["Model", "Links", "Web attacks", "Limits", "Phishing vs. Spam"]
    )
    with tab_model:
        render_model_tab(analysis)
    with tab_urls:
        render_urls_tab(analysis)
    with tab_web:
        st.caption(ui.WEB_ATTACK_NOTE)
        st.markdown(ui.web_attacks_html(analysis.url_report), unsafe_allow_html=True)
    with tab_limits:
        st.markdown(ui.limits_html(analysis.limits), unsafe_allow_html=True)
    with tab_guide:
        st.markdown(ui.educational_guide_html(), unsafe_allow_html=True)


def render_workspace(show_topics: bool, title: str) -> None:
    """Detection tool (left), results panel + recent activity (right), details below."""
    st.markdown(ui.hero_html(title, ui.HEADER_CAPTION, STATUS_PILL), unsafe_allow_html=True)
    if show_topics:
        st.markdown(ui.topic_cards_html(), unsafe_allow_html=True)
    st.markdown(ui.notice_html(ui.ENGLISH_NOTICE), unsafe_allow_html=True)

    editor_col, side_col = st.columns([1.9, 1])

    with editor_col:
        with st.container(border=True):
            st.markdown(ui.tool_title_html(), unsafe_allow_html=True)
            mode_tab_paste, mode_tab_split, mode_tab_upload = st.tabs(
                ["Paste Email", "Subject & Body", "Upload File"]
            )

            with mode_tab_paste:
                st.text_area(
                    "Paste the text of an email (subject and body)",
                    key="email_text",
                    height=240,
                    max_chars=ui.MAX_EMAIL_CHARS,
                )

            with mode_tab_split:
                st.text_input("Subject", key="split_subject", placeholder="e.g. Your account has been suspended")
                st.text_area("Body", key="split_body", height=160, placeholder="Paste the email body here...")
                st.button("Use Subject & Body", key="apply_split", on_click=_apply_split)

            with mode_tab_upload:
                st.file_uploader(
                    "Upload a plain text, .eml or .html file",
                    type=["txt", "eml", "html", "htm"],
                    key="upload_file",
                    on_change=_load_upload,
                )

            left, right = st.columns([1, 5])
            analyze = left.button("Analyze", type="primary")
            right.button("Clear", on_click=_clear)

    if analyze:
        try:
            model = get_model()
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        analysis = analyze_email(st.session_state["email_text"], pipeline=model)
        st.session_state["last_analysis"] = analysis
        history = st.session_state["activity"]
        history.insert(0, ui.activity_entry(analysis, datetime.now()))
        del history[ui.MAX_ACTIVITY :]

    with side_col:
        st.markdown(ui.results_panel_html(st.session_state["last_analysis"]), unsafe_allow_html=True)
        st.markdown(ui.recent_activity_html(st.session_state["activity"], datetime.now()), unsafe_allow_html=True)

    if st.session_state["last_analysis"] is not None:
        render_analysis(st.session_state["last_analysis"])
    else:
        st.markdown(ui.quick_tips_html(), unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="SecureMail: Phishing Detection", layout="wide")
    st.session_state.setdefault("dark_mode", False)
    st.markdown(f"<style>{ui.build_css(st.session_state['dark_mode'])}</style>", unsafe_allow_html=True)

    st.session_state.setdefault("email_text", "")
    st.session_state.setdefault("active_section", "Dashboard")
    st.session_state.setdefault("last_analysis", None)
    st.session_state.setdefault("activity", [])

    with st.sidebar:
        st.markdown(ui.sidebar_brand_html(), unsafe_allow_html=True)
        st.radio(
            "Navigation",
            NAV_ITEMS,
            key="active_section",
            label_visibility="collapsed",
        )
        st.toggle("Dark mode", key="dark_mode")
        st.divider()
        st.header("Sample inbox items")
        st.selectbox(
            "Load an example",
            [NO_EXAMPLE] + list(SAMPLES),
            key="example_choice",
            on_change=_load_example,
        )
        if st.session_state.get("example_choice", NO_EXAMPLE) != NO_EXAMPLE:
            st.caption(f"Loaded example: {st.session_state['example_choice']}")
        st.markdown(ui.note_html(ui.PRIVACY_NOTE), unsafe_allow_html=True)
        st.caption("Reading a run")
        st.markdown(
            "- **Score >= 0.50:** Wording aligns with training spam/phishing examples.\n"
            "- **Score < 0.50:** No strong text signal here, not a clean bill of health.\n"
            "- **URLs:** Parsed offline and defanged (`hxxp`, `[.]`) without visiting pages."
        )
        st.markdown(ui.sidebar_badge_html(), unsafe_allow_html=True)

    search_col, user_col = st.columns([6, 1])
    search_col.text_input(
        "Search",
        key="search_query",
        placeholder="Search for tips, examples... (press Enter)",
        label_visibility="collapsed",
    )
    user_col.markdown(ui.user_chip_html(), unsafe_allow_html=True)
    render_search(st.session_state.get("search_query", ""))

    section = st.session_state["active_section"]

    if section == "Analytics":
        st.markdown(ui.hero_html("Model & Corpus Analytics", ui.HEADER_CAPTION, STATUS_PILL), unsafe_allow_html=True)
        render_performance_section()
    elif section == "Best Practices":
        st.markdown(
            ui.hero_html("Phishing vs. Spam & Best Practices", ui.HEADER_CAPTION, STATUS_PILL),
            unsafe_allow_html=True,
        )
        render_education_section()
    elif section == "Phishing Detection":
        render_workspace(show_topics=False, title="Phishing Detection")
    else:
        render_workspace(show_topics=True, title="AI Phishing Detection")


main()