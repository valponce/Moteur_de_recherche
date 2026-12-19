import networkx as nx
import numpy as np


def construire_graphe(corpus, queries):
    """Graphe oriente des citations un arc A -> B signifie A cite B
    on ne garde que les article connus corpus + requetes"""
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


def retirer_liens_requetes(G, valid):
    """Copie du graphe sans les arc entre une requete et ses candidats
    Sinon on utiliserait directement la reponse les citation pour evaluer"""
    G_eval = G.copy()
    for qid in valid.keys():
        for cid in valid[qid].keys():
            if G_eval.has_edge(qid, cid):
                G_eval.remove_edge(qid, cid)
            if G_eval.has_edge(cid, qid):
                G_eval.remove_edge(cid, qid)
    return G_eval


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
