"""Évaluation complète : split stratifié + test par source, métriques et matrices."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit directement les images
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.train_model import build_pipeline, load_training_data, stratified_split

RESULTS_DIR = Path("results")
PREDICTIONS_DIR = Path("data/processed")
LABELS = [0, 1]
NAMES = ["legitimate", "suspicious"]


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=LABELS).ravel()
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "precision_legitimate": float(precision[0]),
        "recall_legitimate": float(recall[0]),
        "f1_legitimate": float(f1[0]),
        "precision_suspicious": float(precision[1]),
        "recall_suspicious": float(recall[1]),
        "f1_suspicious": float(f1[1]),
        "macro_f1": float(np.mean(f1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "true_suspicious_rate": float(np.mean(y_true == 1)),
        "pred_suspicious_rate": float(np.mean(y_pred == 1)),
    }


def scenarios(df: pd.DataFrame):
    train_df, test_df = stratified_split(df)
    yield "stratified", train_df, test_df
    for source in sorted(df["source"].unique()):
        yield f"holdout_{source}", df[df["source"] != source], df[df["source"] == source]


def save_confusion_matrix(y_true, y_pred, name: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(matrix, display_labels=NAMES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set_title(name)
    fig.savefig(RESULTS_DIR / f"confusion_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows: list[dict]) -> None:
    header = (
        "| Scenario | N test | Accuracy | Macro F1 | Suspicious recall | "
        "Suspicious precision | FP | FN | % suspicious (actual) | % suspicious (predicted) |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [
        f"| {r['scenario']} | {r['n']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
        f"{r['recall_suspicious']:.3f} | {r['precision_suspicious']:.3f} | "
        f"{r['fp']} | {r['fn']} | {r['true_suspicious_rate']:.1%} | "
        f"{r['pred_suspicious_rate']:.1%} |"
        for r in rows
    ]
    (RESULTS_DIR / "evaluation_summary.md").write_text(
        header + "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_training_data()

    rows = []
    for name, train_df, test_df in scenarios(df):
        print(f"\n--- {name} : train={len(train_df)}  test={len(test_df)} ---")
        pipeline = build_pipeline()
        pipeline.fit(train_df["text"], train_df["label"])
        y_pred = pipeline.predict(test_df["text"])
        score = pipeline.predict_proba(test_df["text"])[:, 1]

        metrics = {"scenario": name, **compute_metrics(test_df["label"], y_pred)}
        rows.append(metrics)
        save_confusion_matrix(test_df["label"], y_pred, name)

        out = test_df.copy()
        out["pred"] = y_pred
        out["score"] = score
        out.to_parquet(PREDICTIONS_DIR / f"predictions_{name}.parquet", index=False)

        print(
            f"accuracy={metrics['accuracy']:.3f}  FP={metrics['fp']}  FN={metrics['fn']}  "
            f"actual suspicious={metrics['true_suspicious_rate']:.1%}  "
            f"predicted={metrics['pred_suspicious_rate']:.1%}"
        )

    (RESULTS_DIR / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_summary(rows)
    print("\nWritten to results/: metrics.json, evaluation_summary.md, confusion_*.png")


if __name__ == "__main__":
    main()