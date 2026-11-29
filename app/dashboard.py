"""Tableau de bord Streamlit : fine couche d'affichage de `analyze_email`.

Lancement, depuis la racine du projet :
    streamlit run app/dashboard.py

Aucune logique métier ici : tout vient de `src.predict`, la mise en forme de `app.components`.
Rien n'est écrit sur disque ; aucun lien n'est ouvert.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # les chemins du projet (models/, data/) sont relatifs à la racine

import streamlit as st  # noqa: E402

from app import components as ui  # noqa: E402
from src.predict import analyze_email, load_model  # noqa: E402
from src.synthetic_check import load_samples  # noqa: E402

NO_EXAMPLE = "(aucun)"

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
        st.markdown("**Pousse vers « suspicious »**")
        st.table(ui.term_rows(explanation.top_suspicious))
    with right:
        st.markdown("**Pousse vers « legitimate »**")
        st.table(ui.term_rows(explanation.top_legitimate))
    st.caption(
        "Les poids sont exacts pour le calcul du modèle, mais un mot isolé ne se lit pas comme une règle : "
        "le modèle combine tous les mots."
    )


def render_urls_tab(analysis) -> None:
    st.write(ui.url_summary(analysis.url_report))
    for card in ui.url_cards(analysis.url_report):
        with st.expander(f"{card.title} : {card.severity_label}"):
            st.code(card.defanged_url, language=None)
            st.caption("Lien rendu non cliquable (hxxp, [.]) pour l'affichage.")
            if not card.indicators:
                st.write("Aucun indicateur sur la forme de ce lien.")
            for item in card.indicators:
                st.markdown(f"**{item.id}** ({item.severity_label}) : {item.reason}")
                st.caption(f"Limite : {item.caveat}")


def render_analysis(analysis) -> None:
    render_banner(ui.build_banner(analysis))
    for warning in analysis.warnings:
        st.warning(warning)

    first, second = st.columns(2)
    first.metric("Score du modèle (non calibré)", ui.score_text(analysis))
    second.metric("Couverture du vocabulaire", ui.coverage_text(analysis))

    tab_model, tab_urls, tab_limits = st.tabs(["Modèle", "Liens", "Limites"])
    with tab_model:
        render_model_tab(analysis)
    with tab_urls:
        render_urls_tab(analysis)
    with tab_limits:
        for limit in analysis.limits:
            st.markdown(f"- {limit}")


def main() -> None:
    st.set_page_config(page_title="AI Phishing Detection", layout="wide")
    st.title("AI Phishing Detection : aide au triage")
    st.caption(ui.HEADER_CAPTION)
    st.info(ui.ENGLISH_NOTICE)

    with st.sidebar:
        st.header("Exemples fictifs")
        st.selectbox(
            "Charger un exemple", [NO_EXAMPLE] + list(SAMPLES), key="example_choice", on_change=_load_example
        )
        st.caption(ui.PRIVACY_NOTE)

    st.session_state.setdefault("email_text", "")
    text = st.text_area("Collez le texte d'un email (sujet et corps)", key="email_text", height=260)

    left, right = st.columns([1, 5])
    analyze = left.button("Analyser", type="primary")
    right.button("Effacer", on_click=_clear)

    if analyze:
        try:
            model = get_model()
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        render_analysis(analyze_email(text, pipeline=model))


main()
