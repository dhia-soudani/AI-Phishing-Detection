# Exploration notes (Day 2)

Dataset: MeAJOR v2.0 (Zenodo, DOI 10.5281/zenodo.18471483), 108,685 rows.

## Data quality

- 1 row with no label and no source (dropped); 1,455 missing subjects (replaced with an empty string).
- Exact duplicates (normalized subject + body): 4,155 extra copies (3.8%), mostly benign `trec5` emails. No duplicate group has contradictory labels.
- After token unification and de-duplication: 104,435 rows (57,867 label 0; 46,568 label 1).
- After the final token-free de-duplication used for modeling: 104,040 rows (83,232 train / 20,808 test).

## Sources

Values of `source`: `trec5`, `trec6`, `trec7`, each with both classes. Share of label 1 before cleaning: `trec5` 39.6%, `trec6` 25.3%, `trec7` 55.7%. Median text lengths differ strongly between sources (578 to 1,115 characters) but little between classes inside a source.

## Languages

The `language` column has values such as `en`, `en;en`, `ru`, `tr;en`. English only: 103,758; no English: 4,150 (3.8%); mixed or unknown: 777. Most frequent non-English languages: `ru` 827, `ja` 602, `de` 383, `es` 332, `zh` 315, `fr` 303.

## Nature of label 1 (hypothesis, based on word frequencies)

Share of emails containing each word, label 0 versus label 1:

| Word | Label 0 | Label 1 |
|---|---|---|
| password | 1.4% | 0.7% |
| paypal | < 0.05% | < 0.05% |
| login | 0.7% | 0.4% |
| verify | 0.8% | 0.8% |
| bank | 1.7% | 5.4% |
| click here | 4.3% | 7.7% |
| urgent | 0.5% | 1.6% |

Words typical of credential phishing do not separate label 1; words typical of commercial spam do. Hypothesis: label 1 is mostly spam. This comes from word frequencies, not from a systematic reading of emails.

Consequence: the model may miss credential phishing. This is tested with fictional examples (see `evaluation_report.md`).

## Cleaning decisions

1. Drop rows without a label.
2. Replace a missing subject with an empty string.
3. Model text: subject + body, lowercase, whitespace collapsed, anonymization tokens unified, raw URLs and email addresses masked.
4. Remove exact duplicates before splitting; remove texts that carry contradictory labels.
5. Keep `source` apart, only for bias analysis.

## Application label

"Suspicious (spam/phishing-like)" rather than "Potentially phishing".
