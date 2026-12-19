from matplotlib import pyplot as plt
from networkx import display
from scipy.sparse import find, csr_matrix
import matplotlib.pyplot as plt
import pandas as pd
from scipy.linalg import norm
from IPython.display import display, HTML

BLEU, ORANGE, GRIS = "#68baed", "#fa7e4d", "#a8a692"

def plot_distribution(effectifs, title, xlabel, ylabel, bins=30, couleur_barres=BLEU, log = False):
    """Histogramme avec la mediane en pointilles on lutilise un peu partout"""
    plt.figure()
    if log:
        plt.hist(effectifs, bins=bins, color=couleur_barres, edgecolor="white",log = True)
    else :
        plt.hist(effectifs, bins=bins, color=couleur_barres, edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_comparaison(resultats, metrique, title):
    """Diagramme en barres pour comparer les methode sur une metrique ex auc"""
    noms = [r["methode"] for r in resultats]
    valeurs = [r[metrique] for r in resultats]
    plt.figure(figsize=(9, 4))
    barres = plt.barh(noms, valeurs, color=BLEU)
    for barre, valeur in zip(barres, valeurs):
        plt.text(valeur, barre.get_y() + barre.get_height() / 2, f" {valeur:.3f}", va="center")
    plt.title(title)
    plt.xlabel(metrique)
    plt.xlim(0, 1.1)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_courbe(x, y, title, xlabel, ylabel):
    """Courbe simple par exemple lAUC en fonction dun parametre"""
    plt.figure()
    plt.plot(x, y, marker="o", color=ORANGE)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()



# des options permettent de limiter ou non le nombre de lignes/colonnes affichees
# par exemple
# pd.set_option('display.max_rows', None)

# cette fonction permet dafficher une jolie representation du vecteur v
# ARGS
#   v le vecteur a afficher par ex une ligne de la matrice X
#   features le vocabulaire
#   top_n le nombre de mots maximum a afficher
def print_feats(v, features, top_n = 30):
    _, ids, values = find(v)
    feats = [(ids[i], values[i], features[ids[i]]) for i in range(len(list(ids)))]
    top_feats = sorted(feats, key=lambda x: x[1], reverse=True)[0:top_n]
    return pd.DataFrame({"word" : [t[2] for t in top_feats], "value": [t[1] for t in top_feats]})   

# fonction qui permet dafficher plusieurs table pandas cote a cote cest cadeau
def display_side_by_side(dfs:list, captions:list):
    """affiche plusieurs tableaux cote a cote pour gagner de la place
    dfs la liste des dataframes pandas
    captions la liste des titre
    """
    output = ""
    combined = dict(zip(captions, dfs))
    for caption, df in combined.items():
        output += df.style.set_table_attributes("style='display:inline'").set_caption(caption)._repr_html_()
        output += "&emsp;"
        #output += \xa0\xa0\xa0
    display(HTML(output))