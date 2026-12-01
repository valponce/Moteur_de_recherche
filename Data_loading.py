import json

# chargement du corpus
def load_corpus(file_path):
    corpus = {}
    f = open(file_path, "r", encoding="utf-8")
    for line in f:
        doc = json.loads(line)
        corpus[doc["_id"]] = doc
    f.close()
    return corpus

# chargement des requetes
def load_queries(file_path):
    queries = {}
    f = open(file_path, "r", encoding="utf-8")
    for line in f:
        q = json.loads(line)
        queries[q["_id"]] = q # @Valentine va fusionner cette fonction avec sa version 
    f.close()
    return queries

# chargement de valid.tsv
def load_qrels(file_path):
    qrels = {}
    f = open(file_path, "r", encoding="utf-8")
    lignes = f.readlines()
    f.close()
    for ligne in lignes[1:]:  # on saute la premiere ligne (entete)
        morceaux = ligne.strip().split("\t")
        if len(morceaux) < 3:
            continue
        query_id = morceaux[0]
        doc_id = morceaux[1]
        score = int(morceaux[2])
        if query_id not in qrels:
            qrels[query_id] = {}
        qrels[query_id][doc_id] = score
    return qrels


if __name__ == "__main__":
    corpus = load_corpus("data/corpus.jsonl")
    queries = load_queries("data/queries.jsonl")
    qrels = load_qrels("data/valid.tsv")

    print("nombre de documents :", len(corpus))
    print("nombre de requetes :", len(queries))
    print("nombre de requetes dans valid :", len(qrels))

    # nombre de paires et de pertinents
    nb_paires = 0
    nb_pertinents = 0
    for q in qrels:
        for d in qrels[q]:
            nb_paires = nb_paires + 1
            if qrels[q][d] == 1:
                nb_pertinents = nb_pertinents + 1
    print("nombre de paires :", nb_paires)
    print("proportion de pertinents :", nb_pertinents / nb_paires)

    # un exemple
    premiere_query = list(qrels.keys())[0]
    print()
    print("requete :", queries[premiere_query]["text"])
    for d in qrels[premiere_query]:
        if d in corpus:
            print(qrels[premiere_query][d], corpus[d]["title"])
