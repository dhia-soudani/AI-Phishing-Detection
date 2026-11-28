"""Explique le score du modèle sur des emails de la sonde synthétique (lecture seule).

Exemples :
    python -m src.explain_samples                       # cred_05 et legit_05
    python -m src.explain_samples --ids cred_01 spam_01
    python -m src.explain_samples --global-terms 25     # vue globale (peut contenir des mots vulgaires)

Rien n'est écrit sur le disque. L'explication sert à comprendre et à documenter le modèle,
pas à le corriger : on ne modifie ni le modèle, ni le seuil, ni les données à partir d'elle.
"""
from __future__ import annotations

import argparse

import joblib

from src.explainability import LIMITS_FR, explain_text, format_explanation, top_global_terms
from src.synthetic_check import MODEL_PATH, load_samples

DEFAULT_IDS = ["cred_05", "legit_05"]
EXPECTED_NAMES = {0: "legitimate", 1: "suspicious"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS, help="identifiants d'emails de la sonde")
    parser.add_argument("--top", type=int, default=8, help="termes affichés de chaque côté")
    parser.add_argument(
        "--global-terms", type=int, default=0, metavar="N",
        help="affiche aussi les N termes aux coefficients les plus forts de chaque côté",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} introuvable. Lancez : python -m src.train_model")
    pipeline = joblib.load(MODEL_PATH)

    samples = {sample["id"]: sample for sample in load_samples()}
    unknown = [item for item in args.ids if item not in samples]
    if unknown:
        raise SystemExit(f"Identifiants inconnus : {unknown}. Disponibles : {sorted(samples)}")

    for sample_id in args.ids:
        sample = samples[sample_id]
        print(f"\n{'=' * 70}")
        print(f"{sample_id} | {sample['category']} | attendu : {EXPECTED_NAMES[sample['label']]}")
        print(f"Sujet : {sample['subject']}")
        print("=" * 70)
        print(format_explanation(explain_text(pipeline, f"{sample['subject']} {sample['body']}", args.top)))

    if args.global_terms:
        suspicious, legitimate = top_global_terms(pipeline, args.global_terms)
        print(f"\n{'=' * 70}\nVue globale : coefficients les plus forts (peut contenir des mots vulgaires)")
        print("=" * 70)
        print("Vers « suspicious » :")
        print("  " + ", ".join(f"{term} ({coef:+.1f})" for term, coef in suspicious))
        print("Vers « legitimate » :")
        print("  " + ", ".join(f"{term} ({coef:+.1f})" for term, coef in legitimate))

    print("\nLimites :")
    for limit in LIMITS_FR:
        print(f"  - {limit}")


if __name__ == "__main__":
    main()
