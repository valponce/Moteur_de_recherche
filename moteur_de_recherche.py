from matplotlib import pyplot as plt
from gensim import corpora
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import roc_auc_score
import numpy as np
import os
from gensim.models import LsiModel
from gensim import matutils
from gensim.models.coherencemodel import CoherenceModel


def vectorize_corpus(documents, stop = None, lcase=True, token_pattern=r"(?u)\b[^\d\W_]{2,}\b",
                    stripAccents = None , mindf = 1, maxdf = 1000000, tfidf = False , analyzer ='word'):
    """Vectorise un corpus de documents et cree le vocabulaire associe"""

    if tfidf :
        vectorizer = TfidfVectorizer(
            lowercase=lcase,
            stop_words=stop,
            min_df = mindf,
            max_df = maxdf,
            dtype = np.float32,
            strip_accents = stripAccents,
            token_pattern = token_pattern,
            analyzer = analyzer
        )        
    else:
        vectorizer = CountVectorizer(
            lowercase=lcase,
            stop_words=stop,
            min_df = mindf,
            max_df = maxdf,
            dtype=np.int32,
            strip_accents = stripAccents,
            token_pattern=token_pattern,
            analyzer = analyzer
        )

    corpus_matrix = vectorizer.fit_transform(documents)
    vocab = vectorizer.get_feature_names_out()
    print(f"Shape: {corpus_matrix.shape} (docs x terms) | Vocabulary size: {len(vocab)}")

    return corpus_matrix, vocab, vectorizer

def vectorize_queries(queries_titles,vectorizer):
    """Vectorise les requete avec le vectorizer deja ajuste sur le corpus"""
    return vectorizer.transform(queries_titles)

def evaluation(valid, predictions): 
    accuracy = 0
    recall = 0
    fscore = 0
    nb_queries = 0

    for qid in predictions.keys():
        
        if qid in valid.keys():
            nb_relevant = 0
            nb_queries += 1
            TP = 0
            total = len(predictions[qid])
            for cid in predictions[qid]:
                if cid in valid[qid] and valid[qid][cid] == 1:
                    TP += 1
            precision_q = TP / total

            for cid in valid[qid].keys():
                if valid[qid][cid] == 1:
                    nb_relevant += 1
            recall_q = TP / nb_relevant if nb_relevant > 0 else 0.0

            # la f-mesure est calculee pour chaque requete puis on fait la moyenne
            if precision_q + recall_q > 0:
                fscore_q = 2 * precision_q * recall_q / (precision_q + recall_q)
            else:
                fscore_q = 0

            accuracy += precision_q
            recall += recall_q
            fscore += fscore_q
            
    mean_fscore = fscore / nb_queries
    mean_accuracy = accuracy / nb_queries
    mean_recall = recall / nb_queries

    return mean_accuracy, mean_recall, mean_fscore


def classer_candidats(requetes, documents, query_ids, doc_ids, valid):
    """Pour chaque requete trie ses candidats par cosinus en gardant le score de chaque candidat necessaire pour lAUC
    Renvoie {qid [cid score ]} trie du meilleur au moins bon"""
    position_doc = {}
    for i in range(len(doc_ids)):
        position_doc[doc_ids[i]] = i
    position_query = {}
    for i in range(len(query_ids)):
        position_query[query_ids[i]] = i

    classements = {}
    for qid in valid.keys():
        if qid not in position_query:
            continue
        i = position_query[qid]
        vecteur_q = requetes[i:i+1]   # on garde une matrice dune seule ligne
        resultats = []
        for cid in valid[qid].keys():
            if cid in position_doc:
                j = position_doc[cid]
                score = cosine_similarity(vecteur_q, documents[j:j+1])[0][0]
            else:
                score = 0.0   # candidat absent du corpus
            resultats.append((cid, float(score)))
        resultats.sort(key=lambda x: x[1], reverse=True)
        classements[qid] = resultats
    return classements


def top_k(classements, k=5):
    """Garde les k premiers candidats de chaque requete"""
    predictions = {}
    for qid in classements.keys():
        predictions[qid] = [cid for cid, score in classements[qid][:k]]
    return predictions


def calcul_auc(valid, classements):
    """AUC moyenne probabilite quun candidat pertinent ait un meilleur score quun non pertinent"""
    somme_auc = 0
    n = 0
    for qid in classements.keys():
        vrais = []
        scores = []
        for cid, score in classements[qid]:
            vrais.append(valid[qid][cid])
            scores.append(score)
        # lAUC nexiste que sil y a au moins un 1 et un 0
        if 0 < sum(vrais) < len(vrais):
            somme_auc += roc_auc_score(vrais, scores)
            n += 1
    return somme_auc / n


def evaluer_classements(valid, classements, nom, k=5):
    """Affiche et renvoie precision rappel f-mesure et AUC dune methode"""
    precision, rappel, fscore = evaluation(valid, top_k(classements, k))
    auc = calcul_auc(valid, classements)
    print(f"{nom} -> Précision: {precision*100:.2f}%, Rappel: {rappel*100:.2f}%, F-mesure: {fscore:.3f}, AUC: {auc:.3f}")
    return {"methode": nom, "precision": precision, "rappel": rappel, "fscore": fscore, "auc": auc}


def afficher_exemple(qid, classements, valid, queries, corpus, n=10):
    """Affiche les n premiers candidats dune requete avec leur vraie etiquette 1 = pertinent"""
    print("Requête :", queries[qid]["text"])
    for cid, score in classements[qid][:n]:
        titre = corpus[cid]["title"] if cid in corpus else "(absent du corpus)"
        print(f"  [{valid[qid][cid]}] {score:.3f}  {titre}")
    print()


def load_or_encode_embeddings(file_path,text, model=None):
    if os.path.isfile(file_path):
        print("Embeddings déjà présents.")
        _embedding = np.load(file_path)
    else:
        _embedding = model.encode(
            text,
            batch_size=32,
            show_progress_bar=True,
        )
        np.save(file_path, _embedding)
    return _embedding


def create_gensim_lsa_model(doc_term_matrix, number_of_topics, words, vocab):
    """entraine un modele lsa a partir de la matrice docs x termes et du vocabulaire"""
    id2word = {idx: token for idx, token in enumerate(vocab)}
    corpus = matutils.Sparse2Corpus(doc_term_matrix.T)

    lsamodel = LsiModel(corpus=corpus, num_topics=number_of_topics, id2word=id2word)
    print(lsamodel.print_topics(num_topics=number_of_topics, num_words=words))
    return lsamodel



def rechercher_mots_cles(mots_cles, vectorizer, X, doc_ids, corpus, n=10):
    """petit moteur par mots cles
    on compare la requete avec tous les documents du corpus et on affiche les n premiers"""
    vecteur = vectorizer.transform([mots_cles])
    scores = cosine_similarity(vecteur, X)[0]
    meilleurs = np.argsort(-scores)[:n]
    for rang in range(n):
        i = meilleurs[rang]
        print(f"{rang + 1}. ({scores[i]:.3f}) {corpus[doc_ids[i]]['title']}")


def combiner(classements_a, classements_b, beta):
    """melange les scores de deux methodes
    score = beta * score de a + 1 - beta * score de b"""
    combines = {}
    for qid in classements_a.keys():
        scores_b = dict(classements_b[qid])
        liste = []
        for cid, score_a in classements_a[qid]:
            liste.append((cid, beta * score_a + (1 - beta) * scores_b[cid]))
        liste.sort(key=lambda x: x[1], reverse=True)
        combines[qid] = liste
    return combines


def auc_par_requete(valid, classements):
    """renvoie la liste des auc de chaque requete pour voir si le moteur se trompe partout ou sur quelques requetes"""
    liste_auc = []
    for qid in classements.keys():
        vrais = []
        scores = []
        for cid, score in classements[qid]:
            vrais.append(valid[qid][cid])
            scores.append(score)
        if 0 < sum(vrais) < len(vrais):
            liste_auc.append(roc_auc_score(vrais, scores))
    return liste_auc


def vecteur_themes(ldamodel, bow, ntopics):
    """transforme un document sac de mots en vecteur de probabilite des themes lda"""
    vecteur = np.zeros(ntopics)
    for num_theme, proba in ldamodel.get_document_topics(bow, minimum_probability=0):
        vecteur[num_theme] = proba
    return vecteur

def ecrire_soumission(classements, fichier, fichier_exemple="./data/sample_submission_1.csv", k=5):
    # on met 1 pour les k meilleurs candidats de chaque requete et 0 pour les autres
    etiquettes = {}
    for qid in classements:
        liste = sorted(classements[qid], key=lambda x: x[1], reverse=True)
        rang = 0
        for cid, score in liste:
            if rang < k:
                etiquettes[(qid, cid)] = 1
            else:
                etiquettes[(qid, cid)] = 0
            rang = rang + 1

    # on suit exactement les lignes du fichier exemple de kaggle
    f = open(fichier_exemple, encoding="utf-8")
    lignes = f.readlines()
    f.close()

    sortie = open(fichier, "w", encoding="utf-8")
    sortie.write("RowId,query-id,corpus-id,score\n")
    manquant = 0
    for ligne in lignes[1:]:
        morceaux = ligne.strip().split(",")
        if len(morceaux) < 3:
            continue
        rowid = morceaux[0]
        qid = morceaux[1]
        cid = morceaux[2]
        if (qid, cid) in etiquettes:
            valeur = etiquettes[(qid, cid)]
        else:
            valeur = 0
            manquant = manquant + 1
        sortie.write(rowid + "," + qid + "," + cid + "," + str(valeur) + "\n")
    sortie.close()
    print("Fichier", fichier, "ecrit avec", len(lignes) - 1, "lignes")
    print("paires sans score :", manquant)