# Validation of the URL extractor on the dataset's `urls` column

Sample: 20000 rows with links (seed 42, max 20000).

## Robustness and consistency
- Rows processed without exception: 20000
- Extraction identical to the naive split: 19355
- Rows with a difference: 528 (missing links: 844, extra links: 770)
- Rows with more than 50 links (capped, not compared): 117

Column items ignored because they have no http(s):// or www. (scheme or "no scheme"):
- file : 111
- ftp : 39
- http : 5

## Indicator frequency (share of emails containing at least one link)
Descriptive only: label 1 is mostly old spam, and these links date from the
2000s. This is not a measure of the indicators' performance.

Emails with a link: label 0 = 7666, label 1 = 12294

| Indicator | % label 0 | % label 1 |
|---|---|---|
| brand_in_subdomain | 0.2% | 0.1% |
| credential_words | 0.7% | 0.9% |
| encoded_host | 0.0% | 3.5% |
| hyphen_heavy | 9.9% | 4.5% |
| ip_host | 0.3% | 1.7% |
| many_subdomains | 0.0% | 1.7% |
| no_https | 99.6% | 99.8% |
| nonstandard_port | 0.1% | 0.6% |
| punycode_idn | 0.0% | 0.0% |
| redirect_param | 2.8% | 0.5% |
| unreadable_url | 0.1% | 0.2% |
| unusual_tld | 0.0% | 0.0% |
| url_shortener | 0.1% | 0.0% |
| userinfo_at | 0.0% | 0.1% |

Highest severity per email (share of emails with a link):

| Severity | % label 0 | % label 1 |
|---|---|---|
| high | 0.3% | 1.7% |
| medium | 0.2% | 3.6% |
| low | 99.0% | 94.7% |
| info | 0.2% | 0.0% |
| none | 0.2% | 0.0% |
