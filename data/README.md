# Dataset

**MeAJOR: Merged email Assets from Joint Open-source Repositories** (v2.0)
- Source officielle : https://zenodo.org/records/18471483
- DOI : 10.5281/zenodo.18471483
- Licence : CC BY 4.0 (attribution obligatoire)
- Article : https://arxiv.org/abs/2507.17978
- Fichier utilisé : meajor_cleaned_preprocessed.parquet.gzip
  (MD5 : 78e397ad8447bcdba5a98097921ba8bd)
- Taille : 108 685 emails (la version v2.0 diffère de l'article, qui annonce 135 894)

## Contenu
Emails issus de TREC-05/06/07, Nazario Phishing Corpus et Nigerian Fraud,
anonymisés par jetons ([NAME], [URL], [EMAIL_ADDRESS]...).
Label : 0 = bénin, 1 = phishing.

## Limites connues
- Le label 1 inclut probablement du spam, pas uniquement du phishing (à confirmer par l'EDA).
- Les emails bénins proviennent de corpus anciens (début des années 2000).
- Données anonymisées : l'entrée de l'application est normalisée de la même façon.

## Utilisation dans ce projet
- Entrée du modèle : `subject` + `body` uniquement.
- `source` : analyse de biais seulement, jamais comme variable d'entrée.
- Les données ne sont pas versionnées (data/raw/ est ignoré par Git).

## Téléchargement
Voir les commandes dans le README principal.
