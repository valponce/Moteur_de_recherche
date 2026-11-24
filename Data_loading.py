"""
Chargement des 3 fichiers du projet :
   data/corpus.jsonl  : les articles (id, title, text = résumé, metadata)
 data/queries.jsonl : les requêtes (id, text = TITRE de l'article, metadata)
   data/valid.tsv     : les jugements de pertinence (query-id, corpus-id, score 0/1)
Chaque fichier .jsonl contient UN objet JSON par ligne 
"""
import json
import csv
from collections import defaultdict
from typing import Dict


def load_corpus(file_path: str) -> Dict[str, Dict]:
    """  Lit corpus.jsonl et renvoie un dictionnaire 
        { doc_id : {"title": ..... , "text": ...., "authors": [...], "year": ....,
                    "references": [...], "cited_by": [......]} }
    """
    corpus = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:                   # on saute les lignes vides
                continue
            doc = json.loads(line)            # une ligne = un objet JSON
            meta = doc.get("metadata", {}) or {}
            corpus[doc["_id"]] = {
                "title": doc.get("title", "") or "",  # titre 
                "text": doc.get("text", "") or "",          # le résumé
                "authors": meta.get("authors", []) or [],  # auteurs
                "year": meta.get("year"),  # année
                "references": meta.get("references", []) or [],  # références 
                "cited_by": meta.get("cited_by", []) or [],
            }
    return corpus

def load_queries(file_path: str) -> Dict[str, Dict]:
    """ lire queries.jsonl  On range  le texte dans "title" pour être cohérent avec le corpus
    """
    queries = {}
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            meta = q.get("metadata", {}) or {}
            queries[q["_id"]] = {
                "title": q.get("text", "") or "",
                "text": "",        # pas de résumé
                "authors": meta.get("authors", []) or [],
                "year": meta.get("year"),
                "references": meta.get("references", []) or [],
                "cited_by": meta.get("cited_by", []) or [],
            }
    return queries


def load_qrels(file_path: str) -> Dict[str, Dict[str, int]]:
    """
    fonction pour lire valid.tsv  comme séparateur on a tabulation avec une ligne d'en-tête et renvoie  
    { query_id : { candidat_id : 0 ou 1 } }
    """
    qrels = defaultdict(dict)
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")   # utilise l'en-tête
        for row in reader:
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)


def load_all(data_dir: str = "data"):
    """Charge les trois fichiers d'un coup"""
    corpus = load_corpus(f"{data_dir}/corpus.jsonl")
    queries = load_queries(f"{data_dir}/queries.jsonl")
    qrels = load_qrels(f"{data_dir}/valid.tsv")
    return corpus, queries, qrels


if __name__ == "__main__":
    print("Chargement du dataset...")
    corpus, queries, qrels_valid = load_all("data")

    print(f"Chargé {len(corpus)} documents dans le corpus")
    print(f"Chargé {len(queries)} requêtes")
    print(f"Chargé la pertinence pour {len(qrels_valid)} requêtes (dataset)")

    #  Statistiques  
    n_pairs = sum(len(c) for c in qrels_valid.values())
    n_pos = sum(s for c in qrels_valid.values() for s in c.values())
    print(f"Nombre de paires requête/document : {n_pairs}")
    print(f"Proportion de pertinents : {n_pos / n_pairs:.1%}")

    #  exemple de requête avec candidats positifs et négatifs 
    qid = next(iter(qrels_valid))
    print("\nRequête :", queries.get(qid, {}).get("title", "(absente de queries.jsonl)"))
    for cid, score in list(qrels_valid[qid].items())[:8]:
        titre = corpus.get(cid, {}).get("title", "(absent du corpus)")
        print(f"  [{'+' if score else '-'}] {titre}")
