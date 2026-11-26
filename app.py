import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import bahja_core as b

st.set_page_config(page_title="BAHJA Index", layout="wide")
st.title("BAHJA Index : tableau de bord")
st.caption("Indice composite descriptif (pas un modèle prédictif). Poids et seuils = hypothèses expérimentales à valider.")

@st.cache_data
def get(): 
    df = b.load("data.csv"); return df, b.normalize(df)
df, N = get()

st.sidebar.header("Poids par dimension (simulation)")
w = {d: st.sidebar.slider(d, 0, 100, int(v*100), 5) for d, v in b.EXPERT_W.items()}
if sum(w.values()) == 0: st.sidebar.error("Au moins un poids > 0"); st.stop()
if st.sidebar.button("Réinitialiser"): st.rerun()
group = st.sidebar.selectbox("Filtre", ["Tous", "Marrakchi", "Non Marrakchi"])

D = b.dim_scores(N)
idx = b.index_from_dim_weights(N, w)
ref = b.index_from_dim_weights(N, b.EXPERT_W)
mask = pd.Series(True, index=df.index) if group == "Tous" else (df.marrakchi == (group == "Marrakchi"))
thr = ref.quantile([.25, .5, .75]).values          # seuils fixés sur la pondération de référence
lab = b.labels_from_thresholds(idx, thr)

c1, c2, c3 = st.columns(3)
c1.metric("BAHJA Index moyen", f"{idx[mask].mean():.1f} / 100", f"{idx[mask].mean()-ref[mask].mean():+.1f} vs poids de référence")
c2.metric("Médiane", f"{idx[mask].median():.1f}")
c3.metric("Effectif", int(mask.sum()))

t1, t2, t3, t4, t5 = st.tabs(["Scores", "Contributions", "Profils", "Labels", "Biais & recommandations"])
with t1:
    a, c = st.columns(2)
    dm = D[mask].mean().reset_index(); dm.columns = ["Dimension", "Score"]
    a.plotly_chart(px.bar(dm, x="Score", y="Dimension", orientation="h", range_x=[0, 100], title="Score moyen par dimension"), use_container_width=True)
    c.plotly_chart(px.histogram(idx[mask], nbins=20, labels={"value": "BAHJA Index"}, title="Distribution de l'indice").update_layout(showlegend=False), use_container_width=True)
    df2 = df.assign(Index=idx, Groupe=np.where(df.marrakchi == 1, "Marrakchi", "Non Marrakchi"))
    st.plotly_chart(px.box(df2, x="Groupe", y="Index", points="all", title="Comparaison Marrakchi / non-Marrakchi"), use_container_width=True)
with t2:
    wn = pd.Series(w) / sum(w.values())
    contrib = (D[mask].mean() * wn).sort_values()
    st.plotly_chart(px.bar(contrib, orientation="h", labels={"value": "Points contribués à l'indice", "index": ""}, title="Contribution de chaque dimension"), use_container_width=True)
    st.plotly_chart(px.bar(N[mask].mean().sort_values(), orientation="h", labels={"value": "Score moyen (0-100)", "index": "Item"}, title="Score moyen par item"), use_container_width=True)
with t3:
    X = StandardScaler().fit_transform(D)
    km = KMeans(2, n_init=20, random_state=0).fit(X)
    prof = D.assign(Profil=km.labels_).groupby("Profil").mean().round(1); prof["n"] = np.bincount(km.labels_)
    st.dataframe(prof)
    st.info("Exploratoire : silhouette ≈ 0,30. Les deux groupes différent surtout par le niveau global, pas par des types distincts.")
with t4:
    st.write("Seuils (quartiles de l'échantillon, pondération de référence) :", [round(float(x), 1) for x in thr])
    st.bar_chart(lab[mask].value_counts().reindex(["BAHJA faible", "BAHJA modéré", "BAHJA élevé", "BAHJA excellent"]))
    st.warning("Labels expérimentaux et relatifs à l'échantillon : ce ne sont pas des certifications.")
with t5:
    st.markdown("""**Biais et limites** : désirabilité sociale et effet plafond ; aucune donnée sociodémographique ; questions 13 à 18 absentes ;
29 valeurs 3,5 hors échelle ; α par dimension faibles (0,42–0,64) ; auto-perception « Bahjaoui(e) » non corrélée à l'indice (ρ ≈ 0,09) ; pas de validité prédictive.""")
    rec = {"D1 Contentement": "Pratiques de gratitude, recentrage sur l'instant présent.", "D2 Optimisme": "Résilience et recadrage cognitif.",
           "D3 Communication": "Communication non violente, assertivité.", "D4 Sérénité": "Gestion du stress et de la colère.", "D5 Convivialité": "Activités et rituels collectifs."}
    st.subheader("Dimensions à renforcer en priorité")
    for d, v in D[mask].mean().sort_values().head(2).items(): st.write(f"**{d}** ({v:.1f}) : {rec[d]}")
