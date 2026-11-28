# Notes d'exploration (Jour 2)

Dataset : MeAJOR v2.0 (Zenodo, DOI 10.5281/zenodo.18471483), 108 685 lignes.

## Qualité des données
- 1 ligne sans label ni source (écartée) ; 1 455 sujets manquants (remplacés par "").
- Doublons exacts (subject + body normalisés) : 4 155 copies en trop (3,8 %),
  surtout des emails bénins de trec5. Aucun groupe de doublons à labels contradictoires.
- Après unification des jetons et suppression des doublons : 104 435 lignes
  (57 867 label 0 ; 46 568 label 1).

## Sources
Valeurs de `source` : trec5, trec6, trec7, avec les deux classes chacune.
Part de label 1 avant nettoyage : trec5 39,6 % ; trec6 25,3 % ; trec7 55,7 %.
Les longueurs médianes diffèrent fortement d'une source à l'autre (578 à 1 115 caractères)
mais peu entre classes au sein d'une source.

## Nature du label 1 (hypothèse, à confirmer par lecture d'exemples)
Mots du phishing classique (password, login, verify, suspended, paypal) : pas plus
fréquents en label 1 qu'en label 0. Mots plus fréquents en label 1 : bank, click here,
urgent. Hypothèse : le label 1 recouvre surtout du spam commercial.
Conséquence : le modèle risque de mal détecter un phishing par vol d'identifiants.
À tester au Jour 4 avec des exemples synthétiques.

## Décisions de nettoyage
1. Écarter les lignes sans label.
2. Sujets manquants remplacés par une chaîne vide.
3. Texte du modèle : subject + body, minuscules, espaces réduits, jetons unifiés,
   URLs et adresses brutes masquées.
4. Suppression des doublons exacts avant le split ; textes à labels contradictoires retirés.
5. `source` conservée à part, uniquement pour l'analyse de biais.

## Libellé de l'application
« Suspicious (spam/phishing-like) » plutôt que « Potentially phishing ».