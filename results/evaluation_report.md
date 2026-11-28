# Rapport d'évaluation

Modèle : TF-IDF (unigrammes + bigrammes) + Logistic Regression, texte sans jetons d'anonymisation.
Données : MeAJOR v2.0 nettoyé (voir `data/README.md` et `results/eda_notes.md`).
Graine : `random_state=42`. Le score affiché par l'application est un « score du modèle »,
non calibré, et non une probabilité.

## Ce que mesure ce modèle
Les emails étiquetés « 1 » semblent relever surtout du spam (hypothèse fondée sur des
fréquences de mots, pas sur une lecture systématique). Le modèle sépare donc plutôt
« spam / email légitime » que « phishing / email légitime ». Libellé de l'application :
« Suspicious (spam/phishing-like) ».

## Résultats
| Scénario | Emails de test | Accuracy | Faux positifs | Faux négatifs | % suspicious réel | % suspicious prédit |
|---|---|---|---|---|---|---|
| Split stratifié 80/20 (borne haute) | 20 808 | 0,975 | 252 | 265 | 44,6 % | 44,5 % |
| Test sur trec5 (jamais vu) | 46 322 | 0,826 | 7 547 | 532 | 41,3 % | 56,5 % |
| Test sur trec6 (jamais vu) | 14 649 | 0,940 | 665 | 207 | 23,7 % | 26,9 % |
| Test sur trec7 (jamais vu) | 43 069 | 0,873 | 1 811 | 3 674 | 55,2 % | 50,9 % |

Précision, rappel, F1 par classe et matrices de confusion : `evaluation_summary.md`,
`metrics.json` et `confusion_*.png`.

**À retenir** : sur un corpus non vu, l'accuracy se situe entre 83 % et 94 %. Le score de 97,5 %
du split aléatoire est optimiste (corpus et style identiques à l'entraînement).
Le sens de l'erreur change selon le corpus (surtout des faux positifs sur trec5,
surtout des faux négatifs sur trec7).

## Ablation : jetons d'anonymisation
Le dataset remplace noms, organisations, etc. par des jetons (tok_name...). L'application
ne peut pas les reproduire. Accuracy par variante :

| Variante | stratifié | trec5 | trec6 | trec7 |
|---|---|---|---|---|
| Jetons conservés | 0,982 | 0,861 | 0,944 | 0,876 |
| Seulement tok_url et tok_email_address | 0,978 | 0,822 | 0,940 | 0,864 |
| **Aucun jeton (retenu)** | 0,975 | 0,826 | 0,940 | 0,873 |

Exécutions uniques, sans intervalle de confiance : les écarts inférieurs à un point
ne sont pas interprétés. Variante retenue pour sa cohérence entre entraînement et
application, pas pour son score.

## Analyse des erreurs (jetons conservés)
- Pas de raccourci HTML : les balises sont rares dans toutes les classes.
- Les taux de jetons d'anonymisation (tok_name, tok_financial_info) varient avec la classe,
  d'où l'ablation ci-dessus. Les coefficients de certains jetons (tok_email_separator,
  tok_emoji, tok_symbol) reflètent des artefacts de construction du dataset.
- Faux positifs sur trec7 : bulletins météo automatiques. Faux négatifs sur trec5 :
  spam aux mots déformés (« sh1pp1ng »), non reconnus par un TF-IDF sur mots entiers.

## Sonde synthétique (15 emails écrits par un assistant IA, domaines réservés)
Illustration, pas un benchmark ; aucun réglage n'a été fait à partir d'elle.
- Spams classiques et emails professionnels ordinaires : classés comme attendu.
- Phishing par vol d'identifiants : 6 exemples, scores de 0,27 à 0,98 ; deux sont sous 0,5,
  dont un message sans lien demandant un code à usage unique.
- Une notification de sécurité légitime obtient 0,87, plus que cinq des six phishings.
- Deux emails en français obtiennent des scores quasi identiques (0,85 phishing, 0,84 légitime) :
  le modèle n'a vu que de l'anglais.
  ## Lecture de l'explication sur deux emails de la sonde
Illustration sur deux emails écrits à la main, pas une mesure. Aucun réglage n'a été fait
à partir d'elle.
- cred_05 (phishing rédigé dans un ton professionnel, score 0,273, classé « legitimate ») :
  les termes qui le poussent vers « legitimate » sont du vocabulaire d'entreprise (payroll,
  employees, updated, friday) et le mot « re » (issu de « re-enter »). Les huit termes
  principaux de chaque côté expliquent environ la moitié de l'écart : le reste vient d'une
  somme de petits termes.
- legit_05 (notification de sécurité légitime, score 0,867, classée « suspicious ») : le modèle
  associe l'adresse directe au lecteur (« your », « your account », « you can ») à la classe
  suspicious ; ces termes se recoupent et s'additionnent.
- La couverture du vocabulaire est de 100 % dans les deux cas : elle détecte les textes inconnus
  ou non anglais, pas un style éloigné des données d'entraînement.
- Interprétation (cohérente avec la composition du dataset, non démontrée) : le modèle a appris
  « ton d'entreprise = légitime, adresse directe au lecteur = spam ». Une amélioration future
  consisterait à entraîner sur un corpus de phishing authentique et des emails légitimes récents,
  après vérification de leur licence.

## Limites
- Détection sur le texte seulement : ni expéditeur, ni en-têtes, ni authentification.
- Le dataset est ancien et le label 1 recouvre surtout du spam.
- Anglais uniquement.
- Un email sans lien échappe aussi à l'analyse d'URL.
- Outil d'aide au triage, jamais un verdict.
Un texte sans aucun mot connu du modèle reçoit un score constant de 0,7576
(sigmoïde de la constante de la régression logistique, vérifié), soit « suspicious ».