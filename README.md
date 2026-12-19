# Moteur de recherche darticles scientifiques

Projet du cours MOD 7.2 – Introduction a la science des donnee Ecole Centrale de Lyon

## Le but

Pour un article donne la requete on a une trentaine darticles candidats
5 sont vraiment cites par la requete les autres ont ete choisis au hasard
Le moteur donne un score a chaque candidat et les trie pour que les 5 citations arrivent en haut

## Contenu du dossier

- `BE_CS2.ipynb` le deroule complet exploration approche creuse approche dense LSA/LDA graphe modele final predictions Kaggle
- `load.py` chargement des fichier corpus requetes validtsv test_finaltsv
- `moteur_de_recherche.py` vectorisation classement des candidats evaluation precision rappel f-mesure AUC embeddings LSA
- `graphe.py` graphe des citation statistiques centralites moyenne des voisins modele final
- `visualisation.py` histogrammes et graphiques de comparaison
- `Stop-words-en.txt` mots-outils utilises pour LDA
- `requirements.txt` les bibliotheque a installer
- `data/` les donnees non incluses dans le depot

Le dossier `data/` doit contenir

```
data/corpusjsonl
data/queriesjsonl
data/validtsv
data/test_finaltsv
```

## Installation

Avec Python 3.12

```
python -m pip install -r requirementstxt
```

## Utilisation

Ouvrir `BE_CS2.ipynb` et lancer les cellule dans lordre

- Creer le dossier `models/` avant de lancer les cellules LSA et LDA les modele y sont sauvegardes
- La premiere execution encode le corpus avec sentence-transformers 10 a 15 minutes sans GPU et sauvegarde le resultat dans `data/embeddings_corpus.npy` Les executions suivantes rechargent ce fichier
- La derniere section ecrit le fichier `soumission.csv` pour Kaggle

## Methodes testees

1 **Approche creuse** CountVectorizer et TF-IDF avec plusieurs pretraitement mots-outils titre seul ou titre + resume min_df/max_df bigrammes
2 **Approche dense** embeddings `all-MiniLM-L6-v2`
3 **Approche structure** graphe des citations Networkx embeddings melanges avec ceux des voisin
4 **Exploration** LSA et LDA gensim
5 **Modele final** combinaison du texte dense + TF-IDF des liens directs des voisin en commun et des auteurs en commun

## Evaluation

Sur `valid.tsv` precision@5 rappel@5 f-mesure et AUC calculees pour chaque requete puis moyennees
