from matplotlib import pyplot as plt
from gensim import corpora
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from gensim.models import LsiModel
from gensim import matutils
from gensim.models.coherencemodel import CoherenceModel


def vectorize_corpus(documents, stop = None, lcase=True, token_pattern=r"(?u)\b[^\d\W_]{2,}\b",
                    stripAccents = None , mindf = 1, maxdf = 1000000, tfidf = False , analyzer ='word'):
    """Vectorise un corpus de documents et crée le vocabulaire associé"""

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
    """Vectorise les requêtes avec le vectorizer déjà ajusté sur le corpus"""
    return vectorizer.transform(queries_titles)

def select_kbest(requetes, documents, query_ids, doc_ids, valid, k=5):
    """Calcule la similarité cosinus et retourne les k meilleurs IDs de documents par requête."""
    similarity_matrix = cosine_similarity(requetes, documents)

    predictions = {}
    for row_id, qid in enumerate(query_ids):
        valid_set = set(valid.get(qid, ()))
        valid_doc_indices = np.array(
                [i for i, doc_id in enumerate(doc_ids) if doc_id in valid_set],
                dtype=int,
        )

        topk_id = np.argsort(-similarity_matrix[row_id, valid_doc_indices])[:k]
        best_doc_indices = valid_doc_indices[topk_id]
        predictions[qid] = doc_ids[best_doc_indices].tolist()
    return predictions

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
            accuracy += TP / total

            for cid in valid[qid].keys():
                is_tp = cid in predictions[qid] and valid[qid][cid] == 1
                is_fn = cid not in predictions[qid] and valid[qid][cid] == 1
                if is_tp or is_fn:
                    nb_relevant += 1
            recall += TP / nb_relevant if nb_relevant > 0 else 0.0
            
            if accuracy + recall > 0:
                fscore = 2 * accuracy * recall / (accuracy + recall)
            else:
                fscore = 0
            
    mean_fscore = fscore / nb_queries
    mean_accuracy = accuracy / nb_queries
    mean_recall = recall / nb_queries

    return mean_accuracy, mean_recall, mean_fscore

# # A ajouter dans évaluation AUC
#     vrais = []
#     scores = []
#     for doc_id, score in res:
#         vrais.append(qrels[q][doc_id])
#         scores.append(score)
#     auc = roc_auc_score(vrais, scores)

#     somme_precision = somme_precision + precision
#     somme_rappel = somme_rappel + rappel
#     somme_f = somme_f + f
#     somme_auc = somme_auc + auc
#     n = n + 1


def load_or_encode_embeddings(file_path,text):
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
    """Train an LSA model from a (docs x terms) sparse matrix and vocabulary array."""
    id2word = {idx: token for idx, token in enumerate(vocab)}
    corpus = matutils.Sparse2Corpus(doc_term_matrix.T)

    lsamodel = LsiModel(corpus=corpus, num_topics=number_of_topics, id2word=id2word)
    print(lsamodel.print_topics(num_topics=number_of_topics, num_words=words))
    return lsamodel

