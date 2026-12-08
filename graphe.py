import networkx as nx
import numpy as np


def construire_graphe(corpus, queries): #HJ
    """Graphe orienté """
    G = nx.DiGraph()
    G.add_nodes_from(corpus.keys())
    G.add_nodes_from(queries.keys())

    # une requête peut aussi être dans le corpus  on lit les métadonnées des deux fichiers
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
    """Indicateurs élémentaires du graphe"""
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
    """Renvoie les n articles avec la plus grande valeur de centralité """
    tries = sorted(centralite.items(), key=lambda x: x[1], reverse=True)[:n]
    resultat = []
    for _id, valeur in tries:
        if _id in corpus:
            titre = corpus[_id]["title"]
        else:
            titre = queries[_id]["text"]   # dans queries le titre est dans "text"
        resultat.append((_id, valeur, titre))
    return resultat


def retirer_liens_requetes(G, valid):
    """Copie du graphe sans les arcs entre une requête et ses candidats
    Sinon on utiliserait directement la réponse (les citations) pour évaluer
    
 correction de la faute de surapprentissage  
    
    """
    G_eval = G.copy()
    for qid in valid.keys():
        for cid in valid[qid].keys():
            if G_eval.has_edge(qid, cid):
                G_eval.remove_edge(qid, cid)
            if G_eval.has_edge(cid, qid):
                G_eval.remove_edge(cid, qid)
    return G_eval


def moyenne_voisins(G, embeddings, alpha=0.5):
    """ pour la section 8  la nouuvelle représentation d'un noeud 
    alpha * son embedding + (1 - alpha) * moyenne des embeddings de ses voisins (citants et cités)."""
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
            nouveaux[_id] = embeddings[_id]   # pas de voisin : on garde l'embedding de départ
    return nouveaux
