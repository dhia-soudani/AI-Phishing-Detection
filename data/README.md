# Dataset

**MeAJOR: Merged Email Assets from Joint Open-source Repositories** (v2.0)

- Official source: https://zenodo.org/records/18471483
- DOI: 10.5281/zenodo.18471483
- License: CC BY 4.0 (attribution required)
- Paper: https://arxiv.org/abs/2507.17978
- File used: `meajor_cleaned_preprocessed.parquet.gzip`
  (MD5: `78e397ad8447bcdba5a98097921ba8bd`)
- Dataset size: 108,685 emails (the v2.0 release differs from the paper, which reports 135,894 emails).

## Contents

Publisher's description: Emails collected from TREC-05/06/07, the Nazario Phishing Corpus, and Nigerian Fraud datasets, anonymized using tokens such as `[NAME]`, `[URL]`, and `[EMAIL_ADDRESS]`.

Labels: 0 = benign, 1 = phishing.

**Observations from the actual file used:** The `source` column contains only three values (`trec5`, `trec6`, and `trec7`), each containing both classes. The presence of records originating from the Nazario Phishing Corpus or Nigerian Fraud datasets cannot be verified through this column.

## Known Limitations

- Label 1 likely includes spam, not exclusively phishing (to be further investigated through EDA).
- Benign emails originate from older datasets dating back to the early 2000s.
- The data is anonymized, and the application's input is normalized using the same approach.
- Vocabulary statistics suggest that label 1 predominantly represents spam rather than phishing in the strict sense (see `results/eda_notes.md`).

## How the Dataset Is Used in This Project

- Model input: `subject` + `body` only.
- `source`: Used exclusively for bias analysis and never as a model input feature.
- Les données ne sont pas versionnées (data/raw/ est ignoré par Git).

Voir les commandes dans le README principal.
