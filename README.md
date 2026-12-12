# Dataset

**MeAJOR: Merged email Assets from Joint Open-source Repositories** (v2.0)

- Official source: <https://zenodo.org/records/18471483>
- DOI: 10.5281/zenodo.18471483
- License: **CC BY 4.0** (attribution required)
- Paper: <https://arxiv.org/abs/2507.17978>
- File used: `meajor_cleaned_preprocessed.parquet.gzip` (MD5: `78e397ad8447bcdba5a98097921ba8bd`)
- Size: 108,685 emails (this v2.0 record differs from the paper, which reports 135,894)

The data is **not redistributed** in this repository (`data/raw/` and `data/processed/` are git-ignored). See the Quick start in the main `README.md` for the download command.

## Contents

Publisher's description: emails from TREC-05/06/07, the Nazario phishing corpus and Nigerian Fraud, anonymized with tokens (`[NAME]`, `[URL]`, `[EMAIL_ADDRESS]`...). Label: 0 = benign, 1 = phishing.

What we observed in the file actually used:

- The `source` column only has three values (`trec5`, `trec6`, `trec7`), each with both classes. Emails from Nazario or Nigerian Fraud cannot be identified through this column.
- The `language` column has values such as `en`, `en;en`, `ru`, `tr;en`. English only: 103,758 emails; no English at all: 4,150 (3.8%); mixed or unknown: 777.
- Body text is anonymized with tokens, but the original links are kept in a separate `urls` column.

## Known limitations

- Word-frequency statistics suggest that **label 1 is mostly spam**, not phishing in the strict sense (see `results/eda_notes.md`). The application therefore calls the class *Suspicious (spam/phishing-like)*.
- Benign emails come from old corpora (early 2000s).
- Non-English emails are few, and in the data language may act as a shortcut for the label: the trained model treats a legitimate French email as suspicious (see `results/evaluation_report.md`).
- The data is anonymized: the application normalizes its input in the same way (`prepare_text`), and drops the anonymization tokens, which it cannot reproduce on a real email.

## How it is used in this project

- Model input: `subject` + `body` only (through `prepare_text`).
- `source` is used only for the source-aware evaluation, never as a feature.
- The `urls` column is used only to validate the URL extractor.
- The dataset is cleaned and de-duplicated **before** any split (`python -m src.preprocessing`).

## Model Scope and Language Support

The current machine learning model is designed
for English-language email analysis.

Although the dataset contains emails in multiple
languages, the non-English samples are limited
and may introduce language-related classification bias.

For this reason, multilingual classification is
not currently supported reliably.

URL analysis and HTML security checks are handled
through separate analysis components and are not
directly part of the email classification model.

If you reuse this work, credit the MeAJOR dataset (CC BY 4.0) and its underlying corpora as described on the Zenodo record.
