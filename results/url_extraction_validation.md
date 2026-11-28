# Validation de l'extracteur d'URLs sur la colonne `urls` du dataset

Échantillon : 20000 lignes ayant des liens (graine 42, max 20000).

## Robustesse et cohérence
- Lignes traitées sans exception : 20000
- Extraction identique à la découpe naïve : 19355
- Lignes avec écart : 528 (liens manquants : 844, liens en plus : 770)
- Lignes de plus de 50 liens (plafonnées, non comparées) : 117

Éléments de la colonne ignorés car sans http(s):// ni www. (schéma ou « sans schéma ») :
- file : 111
- ftp : 39
- http : 5

## Fréquence des indicateurs (part des emails contenant au moins un lien)
Descriptif uniquement : le label 1 recouvre surtout du spam ancien, et ces liens datent
des années 2000. Ce n'est pas une mesure de performance des indicateurs.

Emails avec lien : label 0 = 7666, label 1 = 12294

| Indicateur | % label 0 | % label 1 |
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

Gravité la plus haute par email (part des emails avec lien) :

| Gravité | % label 0 | % label 1 |
|---|---|---|
| high | 0.3% | 1.7% |
| medium | 0.2% | 3.6% |
| low | 99.0% | 94.7% |
| info | 0.2% | 0.0% |
| aucun | 0.2% | 0.0% |
