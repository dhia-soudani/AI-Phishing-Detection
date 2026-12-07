# Evaluation report

Model: TF-IDF (unigrams + bigrams) + Logistic Regression, on text without anonymization tokens.
Data: cleaned MeAJOR v2.0 (see `data/README.md` and `results/eda_notes.md`).
Seed: `random_state=42`. The score shown by the application is a "model score": it is not calibrated and is not a probability.

## What this model measures

Label-1 emails seem to be mostly spam (a hypothesis based on word frequencies, not on a systematic reading). The model therefore separates "spam / legitimate email" rather than "phishing / legitimate email". Application label: "Suspicious (spam/phishing-like)". The negative class is shown as "Not flagged by the model", never as "legitimate" or "safe".

## Results

| Scenario | Test emails | Accuracy | Suspicious recall | Suspicious precision | False positives | False negatives | % suspicious (actual) | % suspicious (predicted) |
|---|---|---|---|---|---|---|---|---|
| Random stratified 80/20 split (upper bound) | 20,808 | 0.975 | 0.971 | 0.973 | 252 | 265 | 44.6% | 44.5% |
| Hold out `trec5` (unseen) | 46,322 | 0.826 | 0.972 | 0.711 | 7,547 | 532 | 41.3% | 56.5% |
| Hold out `trec6` (unseen) | 14,649 | 0.940 | 0.940 | 0.831 | 665 | 207 | 23.7% | 26.9% |
| Hold out `trec7` (unseen) | 43,069 | 0.873 | 0.845 | 0.917 | 1,811 | 3,674 | 55.2% | 50.9% |

Confusion matrices: `confusion_*.png`. Full metrics: `metrics.json`, `evaluation_summary.md`.

**Key point.** On a source corpus never seen during training, accuracy is between 83% and 94%. The 97.5% of the random split is optimistic (same corpora and style on both sides). The direction of the errors changes with the corpus: mostly false positives on `trec5`, mostly false negatives on `trec7`. The share of "suspicious" in the training data does not explain the prediction bias on its own: the gap between predicted and actual shares is not proportional to the gap in class proportions (the largest bias is on `trec5`, not on `trec6`), so content and style of each corpus matter more. No threshold was tuned on the hold-outs.

## Ablation: anonymization tokens

The dataset replaces names, organizations and similar items with tokens (`tok_name`...). The application cannot reproduce them on a real email. Accuracy per text variant:

| Text variant | Random split | `trec5` | `trec6` | `trec7` |
|---|---|---|---|---|
| All tokens kept | 0.982 | 0.861 | 0.944 | 0.876 |
| Only link and email-address tokens | 0.978 | 0.822 | 0.940 | 0.864 |
| **No token (used)** | 0.975 | 0.826 | 0.940 | 0.873 |

Single runs, no confidence interval: differences below one point are not interpreted. The variant was chosen for train/inference consistency (`prepare_text` is used in both places), not for its score. Some tokens (`tok_email_separator`, `tok_emoji`, `tok_symbol`) reflect how the dataset was built and would never appear in production.

## Error analysis (with tokens kept)

- No HTML shortcut: HTML tags are rare in all classes.
- Token rates (`tok_name`, `tok_financial_info`) vary with the class, hence the ablation above.
- False positives on `trec7`: automated weather bulletins. False negatives on `trec5`: spam with deformed words (such as "sh1pp1ng"), which a word-level TF-IDF does not recognize.

## Fictional probe (15 emails written by an AI assistant, reserved domains)

An illustration, not a benchmark. Nothing was adjusted using it.

| Email type | Model scores |
|---|---|
| Classic spam (2) | 0.999, 0.963 |
| Plain legitimate work emails (2) | 0.020, 0.094 |
| Legitimate emails with a link (2) | 0.169, 0.480 |
| Credential phishing (6) | 0.977, 0.856, 0.652, 0.525, **0.450**, **0.273** |
| Legitimate security notification (1) | **0.867** |
| French phishing / French legitimate (2) | 0.855 / 0.838 |

- Two phishing emails are missed: one in an ordinary workplace tone, one that asks for a one-time code and contains no link (so URL analysis has nothing to examine).
- A legitimate sign-in notification scores higher than five of the six phishing emails: on the text alone they look alike.
- A text with no word known to the model gets the constant score 0.7576 (the sigmoid of the model's intercept, +1.14), i.e. "suspicious". Verified.

## Reading the explanation on two probe emails

The model score decomposes exactly as intercept + sum of (TF-IDF weight x coefficient), and a test checks it.

- `cred_05` (phishing in a professional tone, score 0.273): the intercept pushes toward "suspicious" (+1.14), the content pulls away by more than 2 points. The word `re` (from "re-enter") weighs most: it appears in 43.2% of benign emails versus 13.4% of label-1 emails, probably because it echoes "Re:" in work replies (not verified). `friday` appears in 2.6% versus 0.7%. Other words weigh without differing between classes (`employees`: 1.7% versus 1.9%): the model combines all words, so a single word is never read as a rule.
- `legit_05` (legitimate notification, score 0.867): the model associates addressing the reader directly (`your`: 51.9% of label-1 emails versus 33.5% of benign ones; `your account`, `to your`) with the suspicious class; these terms overlap and their effects add up.
- Vocabulary coverage is 100% in both cases: it detects unknown or non-English text, not a style that differs from the training data.

Interpretation (consistent with the dataset's composition, not demonstrated): the model learned "workplace tone between colleagues = benign, direct address to the reader = spam".

## Real-world check: a legitimate French email

A legitimate French institutional announcement (140 words, 64% vocabulary coverage) scored **0.91**. The French function words (`la`, `de`, `en`, `pour`, `un`, `des`, `une`) push toward "suspicious". The guardrail does not refuse it because coverage is above the threshold. Hypothesis: in the training data, non-English emails are mostly suspicious, so language acts as a shortcut for the label.

## Guardrails

- `min_coverage` = 1st percentile of vocabulary coverage on test emails (0.364); `min_words` = max(3, 1st percentile of word count) = 4. The rule was written before the results.
- Test emails refused: 1.53% overall; 0.27% of label 0 versus 3.11% of label 1 ("unreadable" correlates with "spam" in this dataset).
- By language group (samples, may have been seen in training, so probably underestimated): English only 0.4%; no English 24.0% (Russian 43.8%, Chinese 41.0%, Japanese 18.6%, French 14.2%, Spanish 11.7%, German 10.4%).
- The 15 probe emails all pass the guardrail, including the two French ones (coverage 0.64 and 0.61).
- Texts longer than 20,000 characters are truncated with a warning.

### Language hint (rejected)

A detector for French, Spanish and German based on function words was built. Rule fixed in advance: threshold = 99.5th percentile on English emails (floor 0.05); adopted only if French detection is at least 80% with false alarms at most 2%. Result: French **67.0%**, Spanish 55.7%, German 54.3%, false alarms 0.72%. Criterion not met: the code stays in the repository, tested but disabled (`"adopted": false` in `models/guardrail.json`).

## URL analysis (validation on the dataset's `urls` column, 20,000 rows)

- No exception on any real row. 2.6% of rows differ from a naive whitespace split; 86% of the differences are trailing punctuation removed on purpose, 8% are duplicates merged by normalization, and no link is actually lost (the 3 unmatched ones are bare `http://` strings).
- Indicator frequencies are descriptive only (old corpus, mostly spam): `no_https` fires on about 99.7% of links; `unusual_tld` is untestable (those extensions did not exist yet); `encoded_host` appears in 3.5% of label-1 emails versus 0.0% of label-0 emails.
- Two defects fixed: a diagnostic script that depended on Python set ordering, and a brand rule that flagged legitimate hosts (`www.impots.gouv.fr`, `outlook.office365.com`, `m.media-amazon.com`).

## Limitations

- Text only: no sender, headers, authentication results or attachments. An email without a link escapes URL analysis.
- Old English dataset; label 1 is mostly spam; credential phishing is detected unevenly.
- The model does not understand French or other languages; the guardrail only catches a fraction of them.
- The score is not a calibrated probability.
- Short, subjective brand, legitimate-domain and extension lists; simplified registered-domain split.
- The probe is small (15 emails) and written by an AI assistant: it shows limits, it measures nothing.
