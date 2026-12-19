import csv
import json
from typing import Dict
import numpy as np
import pandas as pd

def load_json(file_path: str) -> Dict[str, Dict]:
    """
    lit le fichier jsonl ligne par ligne
    et renvoie un dico avec lid de chaque article comme cle
    """
    dict = {}
    with open(file_path, "r") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                obj = json.loads(ligne)
                id = obj.pop("_id")
                dict[id] = obj
                
    return dict

def load_qrels(file_path: str) -> Dict[str, Dict[str, int]]:
    """
    lit valid tsv
    et renvoie pour chaque requete ses candidat avec 1 si pertinent et 0 sinon
    """
    dict = {}
    with open(file_path, "r") as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            if row:
                query_id = row["query-id"]
                corpus_id = row["corpus-id"]
                score =  row["score"]
                if query_id not in dict:
                    dict[query_id] = {corpus_id: int(score)}
                else:
                    dict[query_id].update([(corpus_id,int(score))])
    return dict

def load_embedding(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        data = np.genfromtxt(f, delimiter=",")
    return data

def load_paires(file_path: str) -> Dict[str, Dict[str, int]]:
    """
    lit test final tsv qui na pas de score
    et renvoie pour chaque requete ses candidats avec 0
    """
    dict = {}
    with open(file_path, "r", encoding="utf-8") as f:
        lignes = f.readlines()
    for ligne in lignes[1:]:
        morceaux = ligne.strip().split("\t")
        if len(morceaux) < 2:
            continue
        query_id = morceaux[0]
        corpus_id = morceaux[1]
        if query_id not in dict:
            dict[query_id] = {}
        dict[query_id][corpus_id] = 0
    return dict
