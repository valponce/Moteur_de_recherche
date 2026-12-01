import csv
import json
from typing import Dict
import numpy as np
import pandas as pd

def load_json(file_path: str) -> Dict[str, Dict]:
    """
    Load corpus data from JSONL file.
    Returns dictionary mapping document IDs to document data.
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
    Load relevance judgments from TSV file.
    Returns dictionary mapping query IDs to candidate relevance scores.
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
