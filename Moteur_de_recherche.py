from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score

from Data_loading import load_corpus, load_queries, load_qrels

corpus = load_corpus("data/corpus.jsonl")
queries = load_queries("data/queries.jsonl")
qrels = load_qrels("data/valid.tsv")

# on met le titre et le resume ensemble pour chaque document
ids = []
textes = []
for doc_id in corpus:
    ids.append(doc_id)
    textes.append(corpus[doc_id]["title"] + " " + corpus[doc_id]["text"]) # @Valentine va fusionner cette fonction avec sa version 

# TF-IDF sur tout le corpus
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(textes)

# pour retrouver la ligne d'un document dans X
position = {}
for i in range(len(ids)):
    position[ids[i]] = i


# fonction qui donne les candidats tries par score
def moteur(query_id):
    texte_query = queries[query_id]["text"]
    vecteur_query = vectorizer.transform([texte_query])

    resultats = []
    for doc_id in qrels[query_id]:
        if doc_id in position:
            score = cosine_similarity(vecteur_query, X[position[doc_id]])[0][0]
        else:
            score = 0
        resultats.append((doc_id, score))

    resultats.sort(key=lambda x: x[1], reverse=True)
    return resultats


# exemple sur une requete
q = list(qrels.keys())[0]
print("requete :", queries[q]["text"])
res = moteur(q)
for i in range(10):
    doc_id = res[i][0]
    score = res[i][1]
    print(qrels[q][doc_id], round(score, 3), corpus[doc_id]["title"])


# evaluation sur toutes les requetes
somme_precision = 0
somme_rappel = 0
somme_f = 0
somme_auc = 0
n = 0

for q in qrels:
    if q not in queries:
        continue
    res = moteur(q)

    # les 5 premiers sont consideres comme pertinents
    top5 = []
    for i in range(5):
        top5.append(res[i][0])

    nb_pertinents = 0
    for doc_id in qrels[q]:
        if qrels[q][doc_id] == 1:
            nb_pertinents = nb_pertinents + 1

    bons = 0
    for doc_id in top5:
        if qrels[q][doc_id] == 1:
            bons = bons + 1

    precision = bons / 5
    rappel = bons / nb_pertinents
    if precision + rappel > 0:
        f = 2 * precision * rappel / (precision + rappel)
    else:
        f = 0

    # AUC
    vrais = []
    scores = []
    for doc_id, score in res:
        vrais.append(qrels[q][doc_id])
        scores.append(score)
    auc = roc_auc_score(vrais, scores)

    somme_precision = somme_precision + precision
    somme_rappel = somme_rappel + rappel
    somme_f = somme_f + f
    somme_auc = somme_auc + auc
    n = n + 1

print()
print("precision :", somme_precision / n)
print("rappel :", somme_rappel / n)
print("f-mesure :", somme_f / n)
print("AUC :", somme_auc / n)
