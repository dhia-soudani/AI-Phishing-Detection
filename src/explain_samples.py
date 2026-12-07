"""Explain the model score on probe emails from the synthetic set (read-only).

Examples:
    python -m src.explain_samples                       # cred_05 and legit_05
    python -m src.explain_samples --ids cred_01 spam_01
    python -m src.explain_samples --global-terms 25     # global view (may contain vulgar words)

Nothing is written to disk. The explanation is for understanding and documenting the model,
not for fixing it: neither the model, nor the threshold, nor the data are changed because of it.
"""
from __future__ import annotations

import argparse

import joblib

from src.explainability import LIMITS, explain_text, format_explanation, top_global_terms
from src.synthetic_check import MODEL_PATH, load_samples

DEFAULT_IDS = ["cred_05", "legit_05"]
EXPECTED_NAMES = {0: "legitimate", 1: "suspicious"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS, help="ids of probe emails")
    parser.add_argument("--top", type=int, default=8, help="terms shown on each side")
    parser.add_argument(
        "--global-terms", type=int, default=0, metavar="N",
        help="also show the N terms with the strongest coefficients on each side",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python -m src.train_model")
    pipeline = joblib.load(MODEL_PATH)

    samples = {sample["id"]: sample for sample in load_samples()}
    unknown = [item for item in args.ids if item not in samples]
    if unknown:
        raise SystemExit(f"Unknown ids: {unknown}. Available: {sorted(samples)}")

    for sample_id in args.ids:
        sample = samples[sample_id]
        print(f"\n{'=' * 70}")
        print(f"{sample_id} | {sample['category']} | expected: {EXPECTED_NAMES[sample['label']]}")
        print(f"Subject: {sample['subject']}")
        print("=" * 70)
        print(format_explanation(explain_text(pipeline, f"{sample['subject']} {sample['body']}", args.top)))

    if args.global_terms:
        suspicious, legitimate = top_global_terms(pipeline, args.global_terms)
        print(f"\n{'=' * 70}\nGlobal view: strongest coefficients (may contain vulgar words)")
        print("=" * 70)
        print("Toward \"suspicious\":")
        print("  " + ", ".join(f"{term} ({coef:+.1f})" for term, coef in suspicious))
        print("Toward \"legitimate\":")
        print("  " + ", ".join(f"{term} ({coef:+.1f})" for term, coef in legitimate))

    print("\nLimits:")
    for limit in LIMITS:
        print(f"  - {limit}")


if __name__ == "__main__":
    main()
