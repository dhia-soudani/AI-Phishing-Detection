"""Ablation : le modèle dépend-il des jetons d'anonymisation du dataset ?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import compute_metrics, scenarios
from src.preprocessing import strip_tokens
from src.train_model import build_pipeline, load_data

RESULTS_DIR = Path("results")
REPRODUCIBLE = frozenset({"tok_url", "tok_email_address"})

VARIANTS = {
    "full": lambda text: text,
    "keep_reproducible": lambda text: strip_tokens(text, keep=REPRODUCIBLE),
    "no_tokens": lambda text: strip_tokens(text),
}


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les textes ambigus (labels contradictoires), puis les doublons exacts."""
    ambiguous = df.groupby("text")["label"].transform("nunique") > 1
    return df[~ambiguous].drop_duplicates("text").reset_index(drop=True)


def print_token_coefficients(pipeline) -> None:
    names = np.asarray(pipeline.named_steps["tfidf"].get_feature_names_out())
    coefs = pipeline.named_steps["clf"].coef_[0]
    mask = np.array([n.startswith("tok_") for n in names])
    table = pd.Series(coefs[mask], index=names[mask]).sort_values()
    print("\nCoefficients des jetons (modèle 'full', split stratifié)")
    print("(négatif = pousse vers legitimate, positif = vers suspicious)")
    print(table.round(2).to_string())


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    base = load_data()
    rows = []

    for variant, transform in VARIANTS.items():
        df = base.copy()
        df["text"] = df["text"].map(transform)
        df = dedupe(df)
        print(f"\n##### {variant} : {len(df)} emails après déduplication")

        for name, train_df, test_df in scenarios(df):
            pipeline = build_pipeline()
            pipeline.fit(train_df["text"], train_df["label"])
            y_pred = pipeline.predict(test_df["text"])
            metrics = compute_metrics(test_df["label"], y_pred)
            rows.append({"variant": variant, "scenario": name, **metrics})
            print(
                f"{name:15s} accuracy={metrics['accuracy']:.3f}  "
                f"macroF1={metrics['macro_f1']:.3f}  FP={metrics['fp']}  FN={metrics['fn']}"
            )
            if variant == "full" and name == "stratified":
                print_token_coefficients(pipeline)

    header = (
        "| Variante | Scénario | Accuracy | F1 macro | Rappel suspicious | FP | FN |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    lines = [
        f"| {r['variant']} | {r['scenario']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
        f"{r['recall_suspicious']:.3f} | {r['fp']} | {r['fn']} |"
        for r in rows
    ]
    (RESULTS_DIR / "ablation_summary.md").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print("\nÉcrit : results/ablation_summary.md")


if __name__ == "__main__":
    main()