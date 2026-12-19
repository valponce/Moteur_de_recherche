import networkx as nx
import numpy as np
import pandas as pd


def construire_graphe(corpus, queries):
    """Graphe oriente des citations un arc A -> B signifie A cite B
    On ne garde que les article connus corpus + requetes"""
    G = nx.DiGraph()
    G.add_nodes_from(corpus.keys())
    G.add_nodes_from(queries.keys())

    # une requete peut aussi etre dans le corpus on lit les metadonnees des deux fichiers
    for source in [corpus, queries]:
        for _id in source.keys():
            metadata = source[_id].get("metadata", {})
            for ref in metadata.get("references", []):
                if ref in G:
                    G.add_edge(_id, ref)          # _id cite ref
            for citant in metadata.get("cited_by", []):
                if citant in G:
                    G.add_edge(citant, _id)       # citant cite _id
    return G


def statistiques_graphe(G):
    """Indicateurs elementaires du graphe"""
    degres_entrants = [d for n, d in G.in_degree()]
    degres_sortants = [d for n, d in G.out_degree()]
    print(f"Nombre de noeuds : {G.number_of_nodes()}")
    print(f"Nombre d'arcs : {G.number_of_edges()}")
    print(f"Densité : {nx.density(G):.6f}")
    print(f"Degré entrant  : moyenne = {np.mean(degres_entrants):.2f}, variance = {np.var(degres_entrants):.2f}")
    print(f"Degré sortant  : moyenne = {np.mean(degres_sortants):.2f}, variance = {np.var(degres_sortants):.2f}")
    print(f"Noeuds isolés : {nx.number_of_isolates(G)}")
    return degres_entrants, degres_sortants


def top_centralite(centralite, corpus, queries, n=10):
    """Renvoie les n articles avec la plus grande valeur de centralite"""
    tries = sorted(centralite.items(), key=lambda x: x[1], reverse=True)[:n]
    resultat = []
    for _id, valeur in tries:
        if _id in corpus:
            titre = corpus[_id]["title"]
        else:
            titre = queries[_id]["text"]   # dans queries le titre est dans text
        resultat.append((_id, valeur, titre))
    return resultat


def moyenne_voisins(G, embeddings, alpha=0.5):
    """Nouvelle representation dun noeud
    alpha * son embedding + 1 - alpha * moyenne des embeddings de ses voisin citants et cites"""
    nouveaux = {}
    for _id in embeddings.keys():
        voisins = []
        if _id in G:
            for v in G.predecessors(_id):
                if v in embeddings:
                    voisins.append(embeddings[v])
            for v in G.successors(_id):
                if v in embeddings:
                    voisins.append(embeddings[v])
        if len(voisins) > 0:
            nouveaux[_id] = alpha * embeddings[_id] + (1 - alpha) * np.mean(voisins, axis=0)
        else:
            nouveaux[_id] = embeddings[_id]   # pas de voisin on garde lembedding de depart
    return nouveaux


def score_structure(G, qid, cid):
    """Deux indices tires du graphe pour une paire requete candidat
    - lien 1 si la requete et le candidat sont relies directement arc de premier ordre
    - communs nombre de voisins en commun articles cites ou citants partages"""
    lien = 0
    if G.has_edge(qid, cid) or G.has_edge(cid, qid):
        lien = 1
    voisins_q = set()
    voisins_c = set()
    if qid in G:
        voisins_q = set(G.predecessors(qid)) | set(G.successors(qid))
    if cid in G:
        voisins_c = set(G.predecessors(cid)) | set(G.successors(cid))
    communs = len(voisins_q & voisins_c)
    return lien, communs


def auteurs_communs(qid, cid, corpus, queries):
    """Nombre dauteurs partages entre la requete et le candidat"""
    if qid in queries:
        auteurs_q = set(queries[qid].get("metadata", {}).get("authors", []))
    else:
        auteurs_q = set(corpus[qid].get("metadata", {}).get("authors", []))
    auteurs_c = set()
    if cid in corpus:
        auteurs_c = set(corpus[cid].get("metadata", {}).get("authors", []))
    return len(auteurs_q & auteurs_c)


def classer_final(G, classements_texte, corpus, queries, poids_lien=10, poids_communs=0.5, poids_auteurs=0.5):
    """Score final = score texte cosinus + bonus venant du graphe et des auteurs"""
    classements = {}
    for qid in classements_texte.keys():
        liste = []
        for cid, score_texte in classements_texte[qid]:
            lien, communs = score_structure(G, qid, cid)
            auteurs = auteurs_communs(qid, cid, corpus, queries)
            score = score_texte + poids_lien * lien + poids_communs * np.log1p(communs) + poids_auteurs * auteurs
            liste.append((cid, score))
        liste.sort(key=lambda x: x[1], reverse=True)
        classements[qid] = liste
    return classements


def classer_avec_embeddings(embeddings, valid):
    """trie les candidats de chaque requete avec le cosinus entre leurs embeddings
    requetes et documents sont dans le meme dictionnaire"""
    classements = {}
    for qid in valid.keys():
        liste = []
        for cid in valid[qid].keys():
            if qid in embeddings and cid in embeddings:
                u = embeddings[qid]
                v = embeddings[cid]
                score = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-10)
            else:
                score = 0
            liste.append((cid, score))
        liste.sort(key=lambda x: x[1], reverse=True)
        classements[qid] = liste
    return classements


def tableau_top(centralite, nom, corpus, queries, n=10):
    """tableau pandas avec les n articles les plus centraux"""
    lignes = top_centralite(centralite, corpus, queries, n)
    titres = []
    valeurs = []
    for _id, valeur, titre in lignes:
        titres.append(titre[:60])
        valeurs.append(round(valeur, 5))
    return pd.DataFrame({"titre": titres, nom: valeurs})


def ids_top(centralite, corpus, queries, n=20):
    """ensemble des ids des n articles les plus centraux"""
    ids = set()
    for _id, valeur, titre in top_centralite(centralite, corpus, queries, n):
        ids.add(_id)
    return ids


def part_liens_directs(G, valid):
    """pourcentage de candidats pertinents et non pertinents relies directement a leur requete"""
    nb_pos, lies_pos, nb_neg, lies_neg = 0, 0, 0, 0
    for qid in valid.keys():
        for cid in valid[qid].keys():
            lie = G.has_edge(qid, cid) or G.has_edge(cid, qid)
            if valid[qid][cid] == 1:
                nb_pos += 1
                if lie:
                    lies_pos += 1
            else:
                nb_neg += 1
                if lie:
                    lies_neg += 1
    return lies_pos / nb_pos * 100, lies_neg / nb_neg * 100
