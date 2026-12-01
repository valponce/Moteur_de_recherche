from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def vectorize_corpus(corpus,
        stop = 'english', lcase=True,token_pattern=r"(?u)\b[^\d\W_]{2,}\b",
        stripAccents = None , mindf = 1, maxdf = 10000, tfidf = False , analyzer ='word'):
    """Vectorise un corpus de documents et crée le vocabulaire associé"""
    corpus_titres = [dic["text"] for dic in corpus.values()]
    if tfidf :
        vectorizer = TfidfVectorizer(
            lowercase=lcase,
            stop_words=stop,
            min_df = mindf,
            max_df = maxdf,
            dtype=np.float32,
            strip_accents = stripAccents,
            token_pattern=token_pattern,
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

    
    corpus_matrix = vectorizer.fit_transform(corpus_titres)

    vocab = vectorizer.get_feature_names_out()
    print(f"Shape: {corpus_matrix.shape} (docs x terms) | Vocabulary size: {len(vocab)}")

    return corpus_matrix, vocab, vectorizer

def vectorize_queries(queries,vectorizer):
    """Vectorise les requêtes avec le vectorizer déjà ajusté sur le corpus"""
    queries_titles = [dic["text"] for dic in queries.values()]
    return vectorizer.transform(queries_titles)

def select_kbest(requetes, documents, query_ids, doc_ids, k=10):
    """Calcule la similarité cosinus et retourne les k meilleurs IDs de documents par requête."""
    similarity_matrix = cosine_similarity(requetes, documents)
    
    predictions = {}
    for row_idx, qid in enumerate(query_ids):
        topk_idx = np.argsort(-similarity_matrix[row_idx])[:k]
        predictions[qid] = doc_ids[topk_idx].tolist()
    return predictions

def evaluation(valid, predictions):
    accuracy = 0
    for qid in valid.keys():
        for cid in valid[qid].keys():
            if cid in predictions[qid] and valid[qid][cid] == 1:
                accuracy += valid[qid][cid] 
    return accuracy/len(valid.keys())