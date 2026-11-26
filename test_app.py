import re, joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st
import bahja_core as b

st.set_page_config(page_title="Test BAHJA", page_icon="🌿", layout="centered")

@st.cache_resource
def ref():
    raw = pd.read_csv("data.csv")
    texts = [re.sub(r"^\d+\.\s*", "", c) for c in raw.columns[2:]]
    df = b.load("data.csv"); N = b.normalize(df)
    ref_idx = b.index_from_item_weights(N, pd.Series(1, index=b.ITEMS))   # indice de référence : poids égaux
    thr = joblib.load("bahja_models.joblib")["thresholds"]
    return texts, ref_idx, thr, b.dim_scores(N).mean()

texts, ref_idx, thr, ref_dims = ref()
CHOICES = {"1 : Pas du tout d'accord": 1, "2": 2, "3": 3, "4": 4, "5 : Tout à fait d'accord": 5}
REC = {"D1 Contentement": "Pratiquer la gratitude et savourer l'instant présent.",
       "D2 Optimisme": "Travailler le recadrage des difficultés et la résilience.",
       "D3 Communication": "S'exercer à la communication non violente et à l'assertivité.",
       "D4 Sérénité": "Apprendre à prendre du recul face à la colère et à la frustration.",
       "D5 Convivialité": "Créer davantage de moments de partage et de convivialité."}

st.title("🌿 Test BAHJA")
st.write("15 affirmations, environ 3 minutes. Réponds spontanément : il n'y a pas de bonne ou de mauvaise réponse.")
st.caption("Outil expérimental à visée de réflexion personnelle. Ce n'est ni un diagnostic ni une certification.")

with st.form("test"):
    ans = {}
    for i, (q, t) in enumerate(zip(b.ITEMS, texts), 1):
        ans[q] = st.radio(f"**{i}.** {t}", list(CHOICES), index=None, horizontal=True, key=q)
        st.divider()
    ok = st.form_submit_button("Voir mon score", type="primary")

if ok:
    missing = [q for q, v in ans.items() if v is None]
    if missing:
        st.error(f"Il reste {len(missing)} question(s) sans réponse.")
        st.stop()
    row = pd.DataFrame([{q: CHOICES[v] for q, v in ans.items()}])
    N = b.normalize(row)
    score = float(b.index_from_item_weights(N, pd.Series(1, index=b.ITEMS)).iloc[0])
    label = str(b.labels_from_thresholds(pd.Series([score]), thr).iloc[0])
    pct = float((ref_idx < score).mean() * 100)
    dims = b.dim_scores(N).iloc[0]

    st.header(f"Ton score BAHJA : {score:.0f} / 100")
    st.subheader(label)
    st.progress(int(round(score)))
    st.write(f"Tu te situes au-dessus d'environ **{pct:.0f} %** des 250 personnes de l'échantillon de référence.")

    d = pd.DataFrame({"Toi": dims, "Moyenne de référence": ref_dims}).reset_index().melt("index")
    fig = px.bar(d, x="value", y="index", color="variable", barmode="group", orientation="h",
                 range_x=[0, 100], labels={"value": "Score (0-100)", "index": "", "variable": ""})
    st.plotly_chart(fig)

    st.subheader("Pistes pour progresser")
    for dim, v in dims.sort_values().head(2).items():
        st.write(f"**{dim}** ({v:.0f}/100) : {REC[dim]}")
    st.info("Le label est relatif à l'échantillon de référence (quartiles) et à valider sur un échantillon plus large. "
            "Les scores par dimension reposent sur 3 questions seulement : à lire comme des indications.")
