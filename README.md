# Moteur de recherche darticles scientifiques
 
Projet du cours MOD 7.2 Introduction a la science des donnees Ecole Centrale de Lyon

Groupe : VH 

Hajar Zarguan - Valentine Ponce

## Score Kaggle
 
Notre modele final obtient **0.9955** sur le leaderboard Kaggle avec les donnees de test `test_final.tsv`
Ce score est tres proche de lAUC obtenue sur valid.tsv 0.995 donc le modele generalise bien
![Score Kaggle](Scor_kaggle.png)
 
## Le but
 
Pour un article donne la requete on a une trentaine darticles candidats
5 sont vraiment cites par la requete les autres ont ete choisis au hasard
Le moteur donne un score a chaque candidat et les trie pour que les 5 citations arrivent en haut
 
## Contenu du depot
 
- `BE_CS2.ipynb` le notebook du prof complete avec toutes nos reponses et nos observations
- `load.py` chargement des fichiers corpus requetes valid et test
- `moteur_de_recherche.py` vectorisation classement des candidats evaluation embeddings LSA combinaison soumission
- `graphe.py` graphe des citations statistiques centralites moyenne des voisins modele final
- `visualisation.py` histogrammes et graphiques de comparaison
- `Stop-words-en.txt` mots-outils utilises pour LDA
- `requirements.txt` les bibliotheques a installer
 
Le dossier `data/` nest pas dans le depot il doit contenir
 
```
data/corpus.jsonl
data/queries.jsonl
data/valid.tsv
data/test_final.tsv
data/sample_submission_1.csv
```
 
## Installation et lancement
 
Avec Python 3.12
 
```
python -m pip install -r requirements.txt
```
 
Creer le dossier `models/` puis ouvrir `BE_CS2.ipynb` et lancer les cellules dans lordre
 
- les embeddings sont calcules une seule fois puis sauvegardes dans `data/` en `.npy` MiniLM prend environ 15 minutes et SPECTER environ 4 heures sans GPU
- les modeles LSA et LDA sont sauvegardes dans `models/` mettre `generate_lsa = False` et `generate_lda = False` pour les recharger
- la derniere partie ecrit `soumission.csv` pour Kaggle au format `RowId,query-id,corpus-id,score` dans le meme ordre que `sample_submission_1.csv`
 
## Methodes testees
 
1. **Approche creuse** CountVectorizer et TF-IDF avec plusieurs pretraitements mots-outils min_df max_df stemming
2. **Approche dense** embeddings sentence-transformers MiniLM et SPECTER
3. **Approche structure** graphe des citations avec Networkx chaque embedding est melange avec la moyenne de ses voisins
4. **Exploration** LSA et LDA avec gensim
5. **Modele final** texte dense + TF-IDF + bonus du graphe lien direct et voisins communs
 
Le professeur nous a autorises a utiliser les liens directs entre une requete et ses candidats
 
## Resultats sur valid.tsv
 
Precision et rappel sur les 5 premiers candidats f-mesure et AUC moyennes sur les 700 requetes
 
| Methode | Precision@5 | Rappel@5 | F-mesure | AUC |
|---|---|---|---|---|
| Count min_df/max_df | 0.534 | 0.544 | 0.538 | 0.740 |
| TF-IDF | 0.603 | 0.613 | 0.607 | 0.793 |
| Count par defaut | 0.589 | 0.598 | 0.593 | 0.798 |
| TF-IDF + stemming | 0.635 | 0.645 | 0.639 | 0.820 |
| LSA 500 themes | 0.647 | 0.657 | 0.651 | 0.850 |
| Dense MiniLM | 0.803 | 0.815 | 0.808 | 0.956 |
| Dense SPECTER | 0.799 | 0.811 | 0.804 | 0.962 |
| Dense + voisins alpha = 0.2 | 0.931 | 0.944 | 0.936 | 0.992 |
| Modele final | 0.959 | 0.972 | 0.964 | 0.995 |
 

 
## Ce quon retient
 
- Les embeddings sont bien meilleurs que les mots AUC 0.956 contre 0.820 car ils comparent le sens et pas seulement les mots exacts
- Le graphe des citations est linformation la plus forte 67.9 % des candidats pertinents sont relies directement a leur requete contre 0 % des non pertinents
- Melanger chaque embedding avec ses voisins fait passer lAUC de 0.956 a 0.992
- Les auteurs communs napportent rien sur ces donnees
- LAUC est la mesure la plus fiable car beaucoup de candidats ont le meme score avec lapproche creuse
 