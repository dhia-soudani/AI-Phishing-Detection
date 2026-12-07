"""Validation of the URL extractor on the dataset's `urls` column (read-only).

The body of the dataset's emails is anonymized (links are replaced by a token), but the `urls`
column keeps the original links. We use it to:
  1. check that the extractor does not crash on any real row;
  2. compare its results with a very simple independent extraction;
  3. count the frequency of each indicator per label (descriptive only).

Only aggregated statistics are printed: no link is ever printed.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.threat_intelligence import MAX_URLS, SEVERITY_RANK, analyze_email_urls, extract_urls

RAW_PATH = Path("data/raw/meajor_cleaned_preprocessed.parquet.gzip")
OUTPUT_PATH = Path("results/url_extraction_validation.md")
RANDOM_STATE = 42

_BASELINE_START = re.compile(r"(?i)^(?:https?://|www\.)")


def baseline_urls(urls_text: str) -> set[str]:
    """Deliberately naive independent extraction: split on whitespace."""
    tokens = (t.rstrip("\"'.,;>") for t in urls_text.split())
    return {t for t in tokens if _BASELINE_START.match(t)}


def compare_row(urls_text: str) -> tuple[set[str], set[str], bool]:
    """Return (expected, extracted, capped) for the content of the `urls` column."""
    expected = baseline_urls(urls_text)
    extracted, total_unique = extract_urls(urls_text)
    return expected, set(extracted), total_unique > MAX_URLS


def run(df: pd.DataFrame) -> dict:
    stats = Counter()
    scheme_miss = Counter()
    presence: dict[int, Counter] = {0: Counter(), 1: Counter()}
    top_severity: dict[int, Counter] = {0: Counter(), 1: Counter()}
    emails_by_label = Counter()

    for urls_text, label in zip(df["urls"], df["label"]):
        stats["rows"] += 1
        expected, extracted, capped = compare_row(urls_text)
        report = analyze_email_urls(urls_text)  # ne doit jamais lever d'exception

        if capped:
            stats["rows_capped"] += 1
        elif expected == extracted:
            stats["rows_exact_match"] += 1
        else:
            stats["rows_mismatch"] += 1
            stats["urls_missing"] += len(expected - extracted)
            stats["urls_extra"] += len(extracted - expected)

        for token in urls_text.split():
            if not _BASELINE_START.match(token):
                scheme_miss[token.split(":", 1)[0].lower()[:12] if ":" in token else "(no scheme)"] += 1

        if report.analyses:
            label = int(label)
            emails_by_label[label] += 1
            for indicator_id in {i.id for a in report.analyses for i in a.indicators}:
                presence[label][indicator_id] += 1
            top_severity[label][report.highest_severity or "none"] += 1

    return {
        "stats": stats,
        "scheme_miss": scheme_miss,
        "presence": presence,
        "top_severity": top_severity,
        "emails_by_label": emails_by_label,
    }


def render(result: dict, sample: int) -> str:
    stats, labels = result["stats"], result["emails_by_label"]
    lines = [
        "# Validation of the URL extractor on the dataset's `urls` column",
        "",
        f"Sample: {stats['rows']} rows with links (seed {RANDOM_STATE}, max {sample}).",
        "",
        "## Robustness and consistency",
        f"- Rows processed without exception: {stats['rows']}",
        f"- Extraction identical to the naive split: {stats['rows_exact_match']}",
        f"- Rows with a difference: {stats['rows_mismatch']} "
        f"(missing links: {stats['urls_missing']}, extra links: {stats['urls_extra']})",
        f"- Rows with more than {MAX_URLS} links (capped, not compared): {stats['rows_capped']}",
        "",
        "Column items ignored because they have no http(s):// or www. (scheme or \"no scheme\"):",
    ]
    for scheme, count in result["scheme_miss"].most_common(8):
        lines.append(f"- {scheme} : {count}")
    lines += [
        "",
        "## Indicator frequency (share of emails containing at least one link)",
        "Descriptive only: label 1 is mostly old spam, and these links date from the",
        "2000s. This is not a measure of the indicators' performance.",
        "",
        f"Emails with a link: label 0 = {labels[0]}, label 1 = {labels[1]}",
        "",
        "| Indicator | % label 0 | % label 1 |",
        "|---|---|---|",
    ]
    all_ids = sorted(set(result["presence"][0]) | set(result["presence"][1]))
    for indicator_id in all_ids:
        cells = []
        for label in (0, 1):
            total = labels[label]
            cells.append(f"{result['presence'][label][indicator_id] / total:.1%}" if total else "n/a")
        lines.append(f"| {indicator_id} | {cells[0]} | {cells[1]} |")

    lines += ["", "Highest severity per email (share of emails with a link):", "",
              "| Severity | % label 0 | % label 1 |", "|---|---|---|"]
    order = sorted(SEVERITY_RANK, key=SEVERITY_RANK.get, reverse=True) + ["none"]
    for severity in order:
        cells = []
        for label in (0, 1):
            total = labels[label]
            cells.append(f"{result['top_severity'][label][severity] / total:.1%}" if total else "n/a")
        lines.append(f"| {severity} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def load_sample(sample: int) -> pd.DataFrame:
    df = pd.read_parquet(RAW_PATH, columns=["urls", "label"])
    df = df.dropna(subset=["urls", "label"])
    df = df[df["urls"].str.strip() != ""]
    if len(df) > sample:
        df = df.sample(sample, random_state=RANDOM_STATE)
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=20000, help="maximum number of rows")
    args = parser.parse_args()

    result = run(load_sample(args.sample))
    report = render(result, args.sample)
    print(report)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Written: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
