"""Fonctions communes BAHJA Index (utilisées par le notebook logique et le dashboard)."""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ITEMS = ['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8','Q9','Q10','Q11','Q12','Q19','Q20','Q21']
DIMS = {
    'D1 Contentement': ['Q1','Q2','Q3'],
    'D2 Optimisme': ['Q4','Q5','Q6'],
    'D3 Communication': ['Q7','Q8','Q9'],
    'D4 Sérénité': ['Q10','Q11','Q12'],
    'D5 Convivialité': ['Q19','Q20','Q21'],
}
# Hypothèse métier à valider avec un expert (non issue des données)
EXPERT_W = {'D1 Contentement':.25,'D2 Optimisme':.20,'D3 Communication':.20,'D4 Sérénité':.20,'D5 Convivialité':.15}

def load(path):
    df = pd.read_csv(path)
    df.columns = ['marrakchi','bahjaoui'] + ITEMS
    return df

def normalize(df):
    """Min-max sur l'échelle théorique Likert 1-5 -> 0-100 (pas sur min/max observés)."""
    return (df[ITEMS] - 1) / 4 * 100

def dim_scores(N):
    return pd.DataFrame({d: N[c].mean(axis=1) for d, c in DIMS.items()})

def index_from_dim_weights(N, w):
    D = dim_scores(N)
    w = pd.Series(w)[D.columns]; w = w / w.sum()
    return D @ w

def pca_item_weights(N):
    Z = StandardScaler().fit_transform(N)
    p = PCA(n_components=1).fit(Z)
    l = p.components_[0]
    if l.sum() < 0: l = -l
    l = np.clip(l, 0, None)
    return pd.Series(l / l.sum(), index=ITEMS)

def index_from_item_weights(N, w):
    w = pd.Series(w)[ITEMS]; return N @ (w / w.sum())

def labels_from_thresholds(s, t):
    return pd.cut(s, [-np.inf, t[0], t[1], t[2], np.inf],
                  labels=['BAHJA faible','BAHJA modéré','BAHJA élevé','BAHJA excellent'])
